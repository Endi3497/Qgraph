from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import pennylane as qml
import torch
import torch.nn as nn


class SharedCellMLP(nn.Module):
    def __init__(self, input_dim: int = 10, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.output_dim = hidden_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, cells: torch.Tensor) -> torch.Tensor:
        return self.network(cells)


class GatedAttentionPooling(nn.Module):
    def __init__(self, input_dim: int, attention_dim: int = 64):
        super().__init__()
        self.attn_tanh = nn.Linear(input_dim, attention_dim)
        self.attn_sigmoid = nn.Linear(input_dim, attention_dim)
        self.attn_score = nn.Linear(attention_dim, 1)

    def forward(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if tokens.ndim != 2:
            raise ValueError(f"Expected tokens with shape [N, D], got {tuple(tokens.shape)}")
        if tokens.shape[0] == 0:
            raise ValueError("GatedAttentionPooling received zero tokens.")

        gated = torch.tanh(self.attn_tanh(tokens)) * torch.sigmoid(self.attn_sigmoid(tokens))
        scores = self.attn_score(gated).squeeze(-1)
        weights = torch.softmax(scores, dim=0)
        pooled = torch.sum(weights.unsqueeze(-1) * tokens, dim=0)
        return pooled, weights


class QuantumPatchEncoder(nn.Module):
    def __init__(
        self,
        num_qubits: int = 10,
        backend: str = "lightning.qubit",
        entangling_layers: int = 2,
        seed: int = 7,
    ):
        super().__init__()
        self.num_qubits = num_qubits
        self.backend = backend
        self.entangling_layers = entangling_layers
        self.wires = tuple(range(num_qubits))
        self.pair_indices: List[Tuple[int, int]] = list(combinations(self.wires, 2))
        self.device = qml.device(backend, wires=num_qubits)

        generator = torch.Generator()
        generator.manual_seed(seed)
        init = 0.1 * torch.randn(
            entangling_layers,
            num_qubits,
            3,
            generator=generator,
            dtype=torch.float32,
        )
        self.weights = nn.Parameter(init)

        @qml.qnode(self.device, interface="torch", diff_method="adjoint")
        def circuit(inputs: torch.Tensor, weights: torch.Tensor):
            qml.AngleEmbedding(inputs, wires=self.wires, rotation="Y")
            qml.StronglyEntanglingLayers(weights, wires=self.wires)
            observables = [qml.expval(qml.PauliZ(wire)) for wire in self.wires]
            observables.extend(
                qml.expval(qml.PauliZ(left) @ qml.PauliZ(right))
                for left, right in self.pair_indices
            )
            return observables

        self.circuit = circuit

    @property
    def output_dim(self) -> int:
        return self.num_qubits + len(self.pair_indices)

    def forward(self, patch_features: torch.Tensor) -> torch.Tensor:
        if patch_features.shape[-1] != self.num_qubits:
            raise ValueError(
                f"Expected patch features with dim {self.num_qubits}, got {tuple(patch_features.shape)}"
            )

        angles = torch.pi * torch.clamp(patch_features, min=0.0, max=1.0)
        raw = self.circuit(angles.to(dtype=torch.float32, device="cpu"), self.weights)
        if isinstance(raw, (list, tuple)):
            raw = torch.stack(list(raw))
        return raw.to(dtype=torch.float32)


class SlideClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim1: int = 128,
        hidden_dim2: int = 64,
        dropout: float = 0.2,
        num_classes: int = 2,
    ):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim2, num_classes),
        )

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        return self.network(embedding)


class PatchQuantumSlideClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int = 10,
        cell_hidden_dim: int = 64,
        cell_attention_dim: int = 64,
        patch_attention_dim: int = 64,
        backend: str = "lightning.qubit",
        entangling_layers: int = 2,
        classifier_hidden_dim1: int = 128,
        classifier_hidden_dim2: int = 64,
        dropout: float = 0.2,
        seed: int = 7,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.cell_encoder = SharedCellMLP(input_dim=input_dim, hidden_dim=cell_hidden_dim, dropout=dropout)
        self.cell_pool = GatedAttentionPooling(input_dim=cell_hidden_dim, attention_dim=cell_attention_dim)
        self.patch_projector = nn.Sequential(
            nn.Linear(cell_hidden_dim, input_dim),
            nn.Sigmoid(),
        )
        self.quantum = QuantumPatchEncoder(
            num_qubits=input_dim,
            backend=backend,
            entangling_layers=entangling_layers,
            seed=seed,
        )
        self.patch_pool = GatedAttentionPooling(
            input_dim=self.quantum.output_dim,
            attention_dim=patch_attention_dim,
        )
        self.classifier = SlideClassifier(
            input_dim=self.quantum.output_dim,
            hidden_dim1=classifier_hidden_dim1,
            hidden_dim2=classifier_hidden_dim2,
            dropout=dropout,
            num_classes=2,
        )

    @property
    def slide_dim(self) -> int:
        return self.quantum.output_dim

    def encode_patch(self, patch_cells: torch.Tensor) -> Dict[str, torch.Tensor]:
        if patch_cells.ndim != 2 or patch_cells.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected patch cells with shape [N, {self.input_dim}], got {tuple(patch_cells.shape)}"
            )
        if patch_cells.shape[0] == 0:
            raise ValueError("encode_patch received an empty patch.")

        cell_tokens = self.cell_encoder(patch_cells.to(dtype=torch.float32))
        pooled_cells, cell_attention = self.cell_pool(cell_tokens)
        quantum_inputs = self.patch_projector(pooled_cells)
        patch_embedding = self.quantum(quantum_inputs)
        return {
            "cell_tokens": cell_tokens,
            "cell_attention": cell_attention,
            "pooled_cells": pooled_cells,
            "quantum_inputs": quantum_inputs,
            "patch_embedding": patch_embedding,
        }

    def encode_slide(self, patches: Sequence[torch.Tensor]) -> Dict[str, torch.Tensor]:
        patch_embeddings: List[torch.Tensor] = []
        cell_attentions: List[torch.Tensor] = []
        patch_sizes: List[int] = []

        for patch_cells in patches:
            if patch_cells.shape[0] == 0:
                continue
            encoded_patch = self.encode_patch(patch_cells)
            patch_embeddings.append(encoded_patch["patch_embedding"])
            cell_attentions.append(encoded_patch["cell_attention"])
            patch_sizes.append(int(patch_cells.shape[0]))

        if not patch_embeddings:
            slide_embedding = torch.zeros(self.slide_dim, dtype=torch.float32)
            patch_attention = torch.empty((0,), dtype=torch.float32)
            patch_matrix = torch.empty((0, self.slide_dim), dtype=torch.float32)
        else:
            patch_matrix = torch.stack(patch_embeddings, dim=0)
            slide_embedding, patch_attention = self.patch_pool(patch_matrix)

        return {
            "slide_embedding": slide_embedding,
            "patch_matrix": patch_matrix,
            "patch_attention": patch_attention,
            "cell_attentions": cell_attentions,
            "patch_sizes": patch_sizes,
        }

    def forward_from_patches(self, patches: Sequence[torch.Tensor]) -> Dict[str, torch.Tensor]:
        encoded_slide = self.encode_slide(patches)
        logits = self.classifier(encoded_slide["slide_embedding"].unsqueeze(0)).squeeze(0)
        probabilities = torch.softmax(logits, dim=-1)
        encoded_slide.update(
            {
                "logits": logits,
                "probabilities": probabilities,
            }
        )
        return encoded_slide
