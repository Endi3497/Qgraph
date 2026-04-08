from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

try:
    import torchquantum as tq
    import torchquantum.functional as tqf
    from torchquantum.measurement import expval_joint_analytical
except Exception as exc:  # pragma: no cover - runtime dependency
    tq = None
    tqf = None
    expval_joint_analytical = None
    _TORCHQUANTUM_IMPORT_ERROR = exc
else:
    _TORCHQUANTUM_IMPORT_ERROR = None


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


class FixedTorchQuantumCellPairEncoder(nn.Module):
    def __init__(
        self,
        num_features: int = 10,
        final_rotation: str = "rxry",
        final_rotation_init_scale: float = 0.02,
    ):
        super().__init__()
        if _TORCHQUANTUM_IMPORT_ERROR is not None:
            raise ImportError(
                "torchquantum is required for 6th_take but could not be imported."
            ) from _TORCHQUANTUM_IMPORT_ERROR
        if num_features % 2 != 0:
            raise ValueError(f"Expected an even feature dimension, got {num_features}")

        self.num_features = num_features
        self.qubits_per_cell = num_features // 2
        self.total_qubits = 2 * self.qubits_per_cell
        self.left_wires = tuple(range(self.qubits_per_cell))
        self.right_wires = tuple(range(self.qubits_per_cell, self.total_qubits))
        self.cross_pairs: List[Tuple[int, int]] = list(zip(self.left_wires, self.right_wires))
        self.observable_strings = self._build_observable_strings()
        self.final_rotation = final_rotation
        if final_rotation == "rxry":
            self.final_rotation_params = nn.Parameter(
                float(final_rotation_init_scale) * torch.randn(self.total_qubits, 2, dtype=torch.float32)
            )
        else:
            self.register_parameter("final_rotation_params", None)

    def _build_observable_strings(self) -> List[str]:
        observables: List[str] = []
        for wire in range(self.total_qubits):
            chars = ["I"] * self.total_qubits
            chars[wire] = "Z"
            observables.append("".join(chars))
        for left, right in combinations(range(self.total_qubits), 2):
            chars = ["I"] * self.total_qubits
            chars[left] = "Z"
            chars[right] = "Z"
            observables.append("".join(chars))
        return observables

    @property
    def output_dim(self) -> int:
        return len(self.observable_strings)

    def _repeat_param(self, param: torch.Tensor, batch_size: int) -> torch.Tensor:
        return param.reshape(1).expand(batch_size)

    def _encode_cell(self, qdev, features: torch.Tensor, wires: Sequence[int]) -> None:
        for local_index, wire in enumerate(wires):
            feature_index = 2 * local_index
            tqf.rx(qdev, wires=wire, params=torch.pi * features[:, feature_index])
            tqf.ry(qdev, wires=wire, params=torch.pi * features[:, feature_index + 1])

    def _apply_local_cnot_chain(self, qdev, wires: Sequence[int]) -> None:
        for source, target in zip(wires[:-1], wires[1:]):
            tqf.cnot(qdev, wires=[source, target])

    def _apply_relation_block(self, qdev, relation_weight: torch.Tensor) -> None:
        angle = torch.pi * relation_weight
        for left_wire, right_wire in self.cross_pairs:
            tqf.rzz(qdev, wires=[left_wire, right_wire], params=angle)

    def _apply_final_rotation_block(self, qdev, batch_size: int) -> None:
        if self.final_rotation != "rxry" or self.final_rotation_params is None:
            return
        for wire in range(self.total_qubits):
            rx_angle, ry_angle = self.final_rotation_params[wire]
            tqf.rx(qdev, wires=wire, params=self._repeat_param(rx_angle, batch_size))
            tqf.ry(qdev, wires=wire, params=self._repeat_param(ry_angle, batch_size))

    def _measure(self, qdev) -> torch.Tensor:
        measurements = [expval_joint_analytical(qdev, observable) for observable in self.observable_strings]
        return torch.stack(measurements, dim=1)

    def forward(
        self,
        left_features: torch.Tensor,
        right_features: torch.Tensor,
        relation_weight: torch.Tensor,
    ) -> torch.Tensor:
        if left_features.ndim == 1:
            left_features = left_features.unsqueeze(0)
        if right_features.ndim == 1:
            right_features = right_features.unsqueeze(0)
        if relation_weight.ndim == 0:
            relation_weight = relation_weight.unsqueeze(0)

        left_features = torch.clamp(left_features, min=0.0, max=1.0)
        right_features = torch.clamp(right_features, min=0.0, max=1.0)
        relation_weight = torch.clamp(relation_weight, min=0.0, max=1.0)

        batch_size = int(left_features.shape[0])
        qdev = tq.QuantumDevice(
            n_wires=self.total_qubits,
            bsz=batch_size,
            device=left_features.device,
            record_op=False,
        )

        self._encode_cell(qdev, left_features, self.left_wires)
        self._encode_cell(qdev, right_features, self.right_wires)
        self._apply_local_cnot_chain(qdev, self.left_wires)
        self._apply_local_cnot_chain(qdev, self.right_wires)
        self._apply_relation_block(qdev, relation_weight)
        self._apply_final_rotation_block(qdev, batch_size)
        return self._measure(qdev).to(dtype=torch.float32)


class SubgraphQuantumABMILClassifier(nn.Module):
    def __init__(
        self,
        feature_dim: int = 10,
        edge_pooling: str = "mean",
        edge_attention_dim: int = 64,
        subgraph_attention_dim: int = 64,
        classifier_hidden_dim1: int = 128,
        classifier_hidden_dim2: int = 64,
        dropout: float = 0.2,
        final_rotation: str = "rxry",
        final_rotation_init_scale: float = 0.02,
        distance_normalization: str = "local_median",
        distance_weight_mode: str = "inverse",
        distance_scale: float = 16384.0,
        distance_beta: float = 1.0,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.edge_pooling = edge_pooling
        self.distance_normalization = distance_normalization
        self.distance_weight_mode = distance_weight_mode
        self.distance_scale = float(distance_scale)
        self.distance_beta = float(distance_beta)

        self.quantum = FixedTorchQuantumCellPairEncoder(
            num_features=feature_dim,
            final_rotation=final_rotation,
            final_rotation_init_scale=final_rotation_init_scale,
        )
        if edge_pooling == "attention":
            self.edge_pool = GatedAttentionPooling(self.quantum.output_dim, attention_dim=edge_attention_dim)
        else:
            self.edge_pool = None
        self.subgraph_pool = GatedAttentionPooling(self.quantum.output_dim, attention_dim=subgraph_attention_dim)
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

    def relation_weight_batch(self, coords_i: torch.Tensor, coords_j: torch.Tensor) -> torch.Tensor:
        distances = torch.linalg.norm(coords_i - coords_j, ord=2, dim=1)
        if self.distance_normalization == "local_median":
            positive = distances[distances > 0]
            if positive.numel() == 0:
                scale = torch.tensor(1.0, dtype=distances.dtype, device=distances.device)
            else:
                scale = torch.median(positive)
            normalized = distances / torch.clamp(scale, min=1e-6)
        else:
            scale = max(self.distance_scale, 1e-6)
            normalized = distances / scale
        if self.distance_weight_mode == "gaussian":
            return torch.exp(-self.distance_beta * normalized * normalized)
        if self.distance_weight_mode == "direct":
            return torch.clamp(self.distance_beta * normalized, min=0.0, max=1.0)
        return 1.0 / (1.0 + self.distance_beta * normalized)

    def pool_edge_pairs(self, pair_matrix: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if pair_matrix.shape[0] == 0:
            pooled = torch.zeros(self.patient_dim, dtype=torch.float32, device=pair_matrix.device)
            weights = torch.empty((0,), dtype=torch.float32, device=pair_matrix.device)
            return pooled, weights

        if self.edge_pooling == "max":
            pooled = torch.max(pair_matrix, dim=0).values
            weights = torch.full(
                (pair_matrix.shape[0],),
                1.0 / pair_matrix.shape[0],
                dtype=torch.float32,
                device=pair_matrix.device,
            )
            return pooled, weights

        if self.edge_pooling == "attention":
            assert self.edge_pool is not None
            return self.edge_pool(pair_matrix)

        pooled = torch.mean(pair_matrix, dim=0)
        weights = torch.full(
            (pair_matrix.shape[0],),
            1.0 / pair_matrix.shape[0],
            dtype=torch.float32,
            device=pair_matrix.device,
        )
        return pooled, weights

    def encode_subgraph(
        self,
        cell_features: torch.Tensor,
        cell_coords: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if cell_features.ndim != 2 or cell_features.shape[1] != self.feature_dim:
            raise ValueError(
                f"Expected cell features with shape [N, {self.feature_dim}], got {tuple(cell_features.shape)}"
            )
        if cell_coords.ndim != 2 or cell_coords.shape[1] != 2:
            raise ValueError(f"Expected cell coords with shape [N, 2], got {tuple(cell_coords.shape)}")
        if edge_index.ndim != 2 or edge_index.shape[1] != 2:
            raise ValueError(f"Expected edge_index with shape [E, 2], got {tuple(edge_index.shape)}")

        pair_index_tensor = edge_index.to(device=cell_features.device, dtype=torch.long)

        left_features = cell_features.index_select(0, pair_index_tensor[:, 0])
        right_features = cell_features.index_select(0, pair_index_tensor[:, 1])
        left_coords = cell_coords.index_select(0, pair_index_tensor[:, 0])
        right_coords = cell_coords.index_select(0, pair_index_tensor[:, 1])
        relation_weights = self.relation_weight_batch(left_coords, right_coords).to(dtype=torch.float32)

        pair_matrix = self.quantum(left_features, right_features, relation_weights)
        subgraph_embedding, edge_attention = self.pool_edge_pairs(pair_matrix)

        return {
            "subgraph_embedding": subgraph_embedding,
            "cell_pair_matrix": pair_matrix,
            "cell_pair_indices": pair_index_tensor,
            "cell_relation_weights": relation_weights,
            "edge_attention": edge_attention,
        }

    def encode_patient(
        self,
        subgraph_feature_list: Sequence[torch.Tensor],
        subgraph_coord_list: Sequence[torch.Tensor],
        subgraph_edge_list: Sequence[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        if not (
            len(subgraph_feature_list) == len(subgraph_coord_list) == len(subgraph_edge_list)
        ):
            raise ValueError("Feature, coordinate, and edge lists must have the same length.")
        if not subgraph_feature_list:
            raise ValueError("At least one subgraph is required.")

        subgraph_embeddings: List[torch.Tensor] = []
        subgraph_pair_counts: List[int] = []
        subgraph_cell_counts: List[int] = []
        cell_pair_matrices: List[torch.Tensor] = []
        cell_pair_indices: List[torch.Tensor] = []
        cell_relation_weights: List[torch.Tensor] = []
        edge_attention_weights: List[torch.Tensor] = []

        for cell_features, cell_coords, edge_index in zip(
            subgraph_feature_list,
            subgraph_coord_list,
            subgraph_edge_list,
        ):
            encoded = self.encode_subgraph(
                cell_features=cell_features,
                cell_coords=cell_coords,
                edge_index=edge_index,
            )
            subgraph_embeddings.append(encoded["subgraph_embedding"])
            cell_pair_matrices.append(encoded["cell_pair_matrix"])
            cell_pair_indices.append(encoded["cell_pair_indices"])
            cell_relation_weights.append(encoded["cell_relation_weights"])
            edge_attention_weights.append(encoded["edge_attention"])
            subgraph_pair_counts.append(int(encoded["cell_pair_matrix"].shape[0]))
            subgraph_cell_counts.append(int(cell_features.shape[0]))

        subgraph_matrix = torch.stack(subgraph_embeddings, dim=0)
        patient_embedding, subgraph_attention = self.subgraph_pool(subgraph_matrix)

        return {
            "patient_embedding": patient_embedding,
            "subgraph_matrix": subgraph_matrix,
            "subgraph_attention": subgraph_attention,
            "subgraph_pair_counts": torch.tensor(subgraph_pair_counts, dtype=torch.long, device=subgraph_matrix.device),
            "subgraph_cell_counts": torch.tensor(subgraph_cell_counts, dtype=torch.long, device=subgraph_matrix.device),
            "cell_pair_matrices": cell_pair_matrices,
            "cell_pair_indices": cell_pair_indices,
            "cell_relation_weights": cell_relation_weights,
            "edge_attention_weights": edge_attention_weights,
        }

    def forward_from_subgraphs(
        self,
        subgraph_feature_list: Sequence[torch.Tensor],
        subgraph_coord_list: Sequence[torch.Tensor],
        subgraph_edge_list: Sequence[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        encoded = self.encode_patient(
            subgraph_feature_list=subgraph_feature_list,
            subgraph_coord_list=subgraph_coord_list,
            subgraph_edge_list=subgraph_edge_list,
        )
        logits = self.classifier(encoded["patient_embedding"].unsqueeze(0)).squeeze(0)
        probabilities = torch.softmax(logits, dim=-1)
        encoded.update(
            {
                "logits": logits,
                "probabilities": probabilities,
            }
        )
        return encoded
