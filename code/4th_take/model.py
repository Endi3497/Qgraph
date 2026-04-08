from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import pennylane as qml
import torch
import torch.nn as nn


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


class PairwiseQuantumRelationEncoder(nn.Module):
    def __init__(
        self,
        num_features: int = 10,
        backend: str = "lightning.qubit",
        local_layers: int = 1,
        post_layers: int = 1,
        relation_gate: str = "isingzz",
        seed: int = 7,
    ):
        super().__init__()
        self.num_features = num_features
        if num_features % 2 != 0:
            raise ValueError(f"Expected an even feature dimension, got {num_features}")
        self.qubits_per_subgraph = num_features // 2
        self.total_qubits = 2 * self.qubits_per_subgraph
        self.backend = backend
        self.local_layers = local_layers
        self.post_layers = post_layers
        self.relation_gate = relation_gate
        self.left_wires = tuple(range(self.qubits_per_subgraph))
        self.right_wires = tuple(range(self.qubits_per_subgraph, self.total_qubits))
        self.all_wires = tuple(range(self.total_qubits))
        self.cross_pairs: List[Tuple[int, int]] = [
            (left, right) for left, right in zip(self.left_wires, self.right_wires)
        ]
        self.measurement_pairs: List[Tuple[int, int]] = list(combinations(self.all_wires, 2))
        self.device = qml.device(backend, wires=self.total_qubits)

        generator = torch.Generator()
        generator.manual_seed(seed)
        local_init = 0.08 * torch.randn(
            local_layers,
            self.qubits_per_subgraph,
            3,
            generator=generator,
            dtype=torch.float32,
        )
        post_init = 0.08 * torch.randn(
            post_layers,
            self.total_qubits,
            3,
            generator=generator,
            dtype=torch.float32,
        )
        relation_init = torch.zeros(self.qubits_per_subgraph, dtype=torch.float32)

        self.local_weights = nn.Parameter(local_init)
        self.post_weights = nn.Parameter(post_init)
        self.relation_logits = nn.Parameter(relation_init)

        def encode_subgraph(features: torch.Tensor, wires: Sequence[int]) -> None:
            for wire_offset, wire in enumerate(wires):
                feature_index = 2 * wire_offset
                qml.RX(torch.pi * features[feature_index], wires=wire)
                qml.RY(torch.pi * features[feature_index + 1], wires=wire)

        @qml.qnode(self.device, interface="torch", diff_method="adjoint")
        def circuit(
            left_angles: torch.Tensor,
            right_angles: torch.Tensor,
            relation_weight: torch.Tensor,
            local_weights: torch.Tensor,
            post_weights: torch.Tensor,
            relation_logits: torch.Tensor,
        ):
            encode_subgraph(left_angles, self.left_wires)
            encode_subgraph(right_angles, self.right_wires)
            qml.StronglyEntanglingLayers(local_weights, wires=self.left_wires)
            qml.StronglyEntanglingLayers(local_weights, wires=self.right_wires)

            strengths = torch.sigmoid(relation_logits)
            for feature_index, (left_wire, right_wire) in enumerate(self.cross_pairs):
                angle = torch.pi * relation_weight * strengths[feature_index]
                if self.relation_gate == "crz":
                    qml.CRZ(angle, wires=[left_wire, right_wire])
                else:
                    qml.IsingZZ(angle, wires=[left_wire, right_wire])

            qml.StronglyEntanglingLayers(post_weights, wires=self.all_wires)

            observables = [qml.expval(qml.PauliZ(wire)) for wire in self.all_wires]
            observables.extend(
                qml.expval(qml.PauliZ(left) @ qml.PauliZ(right))
                for left, right in self.measurement_pairs
            )
            return observables

        self.circuit = circuit

    @property
    def output_dim(self) -> int:
        return self.total_qubits + len(self.measurement_pairs)

    def forward(
        self,
        left_features: torch.Tensor,
        right_features: torch.Tensor,
        relation_weight: torch.Tensor,
    ) -> torch.Tensor:
        left_angles = torch.clamp(left_features, min=0.0, max=1.0)
        right_angles = torch.clamp(right_features, min=0.0, max=1.0)
        relation_weight = torch.clamp(relation_weight, min=0.0, max=1.0)
        raw = self.circuit(
            left_angles.to(dtype=torch.float32, device="cpu"),
            right_angles.to(dtype=torch.float32, device="cpu"),
            relation_weight.to(dtype=torch.float32, device="cpu"),
            self.local_weights,
            self.post_weights,
            self.relation_logits,
        )
        if isinstance(raw, (list, tuple)):
            raw = torch.stack(list(raw))
        return raw.to(dtype=torch.float32)


class PairwiseQuantumPatientClassifier(nn.Module):
    def __init__(
        self,
        feature_dim: int = 10,
        backend: str = "lightning.qubit",
        local_layers: int = 1,
        post_layers: int = 1,
        relation_gate: str = "isingzz",
        pooling: str = "mean",
        pair_attention_dim: int = 64,
        classifier_hidden_dim1: int = 128,
        classifier_hidden_dim2: int = 64,
        dropout: float = 0.2,
        distance_weight_mode: str = "inverse",
        distance_scale: float = 16384.0,
        distance_beta: float = 1.0,
        seed: int = 7,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.pooling = pooling
        self.distance_weight_mode = distance_weight_mode
        self.distance_scale = float(distance_scale)
        self.distance_beta = float(distance_beta)
        self.quantum = PairwiseQuantumRelationEncoder(
            num_features=feature_dim,
            backend=backend,
            local_layers=local_layers,
            post_layers=post_layers,
            relation_gate=relation_gate,
            seed=seed,
        )
        if pooling == "attention":
            self.pair_pool = GatedAttentionPooling(self.quantum.output_dim, attention_dim=pair_attention_dim)
        else:
            self.pair_pool = None
        self.classifier = SlideClassifier(
            input_dim=self.quantum.output_dim,
            hidden_dim1=classifier_hidden_dim1,
            hidden_dim2=classifier_hidden_dim2,
            dropout=dropout,
            num_classes=2,
        )

    @property
    def patient_dim(self) -> int:
        return self.quantum.output_dim

    def relation_weight(self, coord_i: torch.Tensor, coord_j: torch.Tensor) -> torch.Tensor:
        distance = torch.linalg.norm(coord_i - coord_j, ord=2)
        scale = max(self.distance_scale, 1e-6)
        normalized = distance / scale
        if self.distance_weight_mode == "gaussian":
            return torch.exp(-self.distance_beta * normalized * normalized)
        if self.distance_weight_mode == "direct":
            return torch.clamp(self.distance_beta * normalized, min=0.0, max=1.0)
        return 1.0 / (1.0 + self.distance_beta * normalized)

    def enumerate_pairs(self, num_subgraphs: int) -> List[Tuple[int, int]]:
        if num_subgraphs <= 1:
            return [(0, 0)]
        return list(combinations(range(num_subgraphs), 2))

    def pool_pairs(self, pair_matrix: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if pair_matrix.shape[0] == 0:
            pooled = torch.zeros(self.patient_dim, dtype=torch.float32)
            weights = torch.empty((0,), dtype=torch.float32)
            return pooled, weights

        if self.pooling == "max":
            pooled = torch.max(pair_matrix, dim=0).values
            weights = torch.full(
                (pair_matrix.shape[0],),
                1.0 / pair_matrix.shape[0],
                dtype=torch.float32,
            )
            return pooled, weights

        if self.pooling == "attention":
            assert self.pair_pool is not None
            return self.pair_pool(pair_matrix)

        pooled = torch.mean(pair_matrix, dim=0)
        weights = torch.full(
            (pair_matrix.shape[0],),
            1.0 / pair_matrix.shape[0],
            dtype=torch.float32,
        )
        return pooled, weights

    def encode_patient(
        self,
        subgraph_features: torch.Tensor,
        subgraph_coords: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if subgraph_features.ndim != 2 or subgraph_features.shape[1] != self.feature_dim:
            raise ValueError(
                f"Expected subgraph features with shape [N, {self.feature_dim}], got {tuple(subgraph_features.shape)}"
            )
        if subgraph_coords.ndim != 2 or subgraph_coords.shape[1] != 2:
            raise ValueError(f"Expected subgraph coords with shape [N, 2], got {tuple(subgraph_coords.shape)}")

        num_subgraphs = int(subgraph_features.shape[0])
        pair_indices = self.enumerate_pairs(num_subgraphs)
        pair_embeddings: List[torch.Tensor] = []
        pair_weights: List[torch.Tensor] = []

        for left_index, right_index in pair_indices:
            weight = self.relation_weight(subgraph_coords[left_index], subgraph_coords[right_index])
            embedding = self.quantum(subgraph_features[left_index], subgraph_features[right_index], weight)
            pair_embeddings.append(embedding)
            pair_weights.append(weight.to(dtype=torch.float32))

        pair_matrix = torch.stack(pair_embeddings, dim=0)
        relation_weights = torch.stack(pair_weights, dim=0)
        patient_embedding, pair_attention = self.pool_pairs(pair_matrix)

        return {
            "patient_embedding": patient_embedding,
            "pair_matrix": pair_matrix,
            "pair_attention": pair_attention,
            "pair_indices": torch.tensor(pair_indices, dtype=torch.long),
            "relation_weights": relation_weights,
        }

    def forward_from_subgraphs(
        self,
        subgraph_features: torch.Tensor,
        subgraph_coords: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        encoded = self.encode_patient(subgraph_features=subgraph_features, subgraph_coords=subgraph_coords)
        logits = self.classifier(encoded["patient_embedding"].unsqueeze(0)).squeeze(0)
        probabilities = torch.softmax(logits, dim=-1)
        encoded.update(
            {
                "logits": logits,
                "probabilities": probabilities,
            }
        )
        return encoded
