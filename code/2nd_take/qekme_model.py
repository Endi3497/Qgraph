from itertools import combinations
from typing import Dict, List, Tuple

import pennylane as qml
import torch
import torch.nn as nn


class QEKMEFeatureExtractor(nn.Module):
    def __init__(
        self,
        num_qubits: int = 10,
        backend: str = "lightning.qubit",
        entangling_layers: int = 1,
        reupload_layers: int = 3,
        seed: int = 7,
    ):
        super().__init__()
        self.num_qubits = num_qubits
        self.backend = backend
        self.entangling_layers = entangling_layers
        self.reupload_layers = reupload_layers
        self.wires = tuple(range(num_qubits))
        self.pair_indices: List[Tuple[int, int]] = list(combinations(self.wires, 2))
        self.device = qml.device(backend, wires=num_qubits)
        generator = torch.Generator()
        generator.manual_seed(seed)
        entangling_weights = 2.0 * torch.pi * torch.rand(
            reupload_layers,
            entangling_layers,
            num_qubits,
            3,
            generator=generator,
            dtype=torch.float32,
        )
        self.register_buffer("entangling_weights", entangling_weights)

        @qml.qnode(self.device, interface="torch")
        def circuit(row_features: torch.Tensor, entangling_weights: torch.Tensor):
            for block_weights in entangling_weights:
                qml.AngleEmbedding(row_features, wires=self.wires, rotation="Y")
                qml.StronglyEntanglingLayers(block_weights, wires=self.wires)
            observables = [qml.expval(qml.PauliZ(wire)) for wire in self.wires]
            observables.extend(
                qml.expval(qml.PauliZ(left) @ qml.PauliZ(right))
                for left, right in self.pair_indices
            )
            return observables

        self.circuit = circuit

    @property
    def row_output_dim(self) -> int:
        return self.num_qubits + len(self.pair_indices)

    @property
    def output_dim(self) -> int:
        return self.row_output_dim * 2

    def encode_row(self, row_features: torch.Tensor) -> torch.Tensor:
        row_features = torch.clamp(row_features.detach(), min=0.0, max=1.0).to(dtype=torch.float32, device="cpu")
        row_angles = torch.pi * row_features
        raw = self.circuit(row_angles, self.entangling_weights.cpu())
        if isinstance(raw, (list, tuple)):
            raw = torch.stack(list(raw))
        return raw.to(dtype=torch.float32, device="cpu")

    def encode_rows(self, patient_rows: torch.Tensor) -> torch.Tensor:
        if patient_rows.ndim != 2 or patient_rows.shape[1] != self.num_qubits:
            raise ValueError(
                f"Expected patient rows with shape [T, {self.num_qubits}], got {tuple(patient_rows.shape)}"
            )
        if patient_rows.shape[0] == 0:
            return torch.empty((0, self.row_output_dim), dtype=torch.float32)

        with torch.no_grad():
            return torch.stack([self.encode_row(row_features) for row_features in patient_rows], dim=0)

    def aggregate_patient(self, patient_rows: torch.Tensor) -> torch.Tensor:
        row_embeddings = self.encode_rows(patient_rows)
        if row_embeddings.shape[0] == 0:
            return torch.zeros(self.output_dim, dtype=torch.float32)
        mean_embedding = row_embeddings.mean(dim=0)
        std_embedding = row_embeddings.std(dim=0, unbiased=False)
        return torch.cat([mean_embedding, std_embedding], dim=0)

    def forward(self, patient_rows: torch.Tensor) -> torch.Tensor:
        return self.aggregate_patient(patient_rows)


class MLPClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int = 110,
        hidden_dim1: int = 128,
        hidden_dim2: int = 64,
        dropout: float = 0.2,
        num_classes: int = 2,
    ):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim2, num_classes),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.network(embeddings)


class QEKMEHybridClassifier(nn.Module):
    def __init__(self, extractor: QEKMEFeatureExtractor, classifier: MLPClassifier):
        super().__init__()
        self.extractor = extractor
        self.classifier = classifier

    def forward_from_rows(self, patient_rows: torch.Tensor) -> Dict[str, torch.Tensor]:
        embedding = self.extractor.aggregate_patient(patient_rows)
        logits = self.classifier(embedding.unsqueeze(0)).squeeze(0)
        probabilities = torch.softmax(logits, dim=-1)
        return {
            "embedding": embedding,
            "logits": logits,
            "probabilities": probabilities,
        }

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.classifier(embeddings)
