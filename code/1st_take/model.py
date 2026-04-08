import math
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig
from data_loader import GraphNode, PatchSample, SlideSample


@dataclass
class CompressionTrace:
    level_index: int
    encoder_name: str
    input_nodes: int
    pair_count: int
    passthrough_count: int
    output_nodes: int


@dataclass
class CompressionOutput:
    node: GraphNode
    traces: List[CompressionTrace]
    reconstruction_losses: List[torch.Tensor]


def clip01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def midpoint(a: Tuple[float, float], b: Tuple[float, float]) -> Tuple[float, float]:
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


def squared_distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return dx * dx + dy * dy


def greedy_nearest_neighbor_pairs(
    nodes: Sequence[GraphNode],
) -> Tuple[List[Tuple[GraphNode, GraphNode]], List[GraphNode]]:
    unused = list(nodes)
    pairs: List[Tuple[GraphNode, GraphNode]] = []

    while len(unused) >= 2:
        best_i = 0
        best_j = 1
        best_distance = squared_distance(unused[0].coord, unused[1].coord)
        for i in range(len(unused)):
            for j in range(i + 1, len(unused)):
                distance = squared_distance(unused[i].coord, unused[j].coord)
                if distance < best_distance:
                    best_distance = distance
                    best_i = i
                    best_j = j

        second = unused.pop(best_j)
        first = unused.pop(best_i)
        pairs.append((first, second))

    return pairs, unused


class PennyLaneQuantumPairReducer(nn.Module):
    def __init__(self, model_config: ModelConfig):
        super().__init__()
        self.model_config = model_config
        self.wires = tuple(range(model_config.total_qubits))
        self.device = qml.device(model_config.backend, wires=model_config.total_qubits)

        @qml.qnode(self.device, interface="torch", diff_method="adjoint")
        def circuit(inputs: torch.Tensor, weights: torch.Tensor):
            for wire in self.wires:
                qml.Hadamard(wires=wire)
                qml.RZ(math.pi * inputs[wire], wires=wire)
            qml.StronglyEntanglingLayers(weights, wires=self.wires)
            return [qml.expval(qml.PauliZ(wire)) for wire in range(model_config.qubits_per_node)]

        self.circuit = circuit

    def forward(self, features_a: torch.Tensor, features_b: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        inputs = torch.cat([features_a, features_b], dim=0)
        raw = self.circuit(inputs, weights)
        if isinstance(raw, (list, tuple)):
            raw = torch.stack(list(raw))
        return ((raw + 1.0) / 2.0).to(dtype=torch.float32)


class PennyLaneQuantumPairDecoder(nn.Module):
    def __init__(self, model_config: ModelConfig):
        super().__init__()
        self.model_config = model_config
        self.wires = tuple(range(model_config.total_qubits))
        self.latent_wires = tuple(range(model_config.qubits_per_node))
        self.device = qml.device(model_config.backend, wires=model_config.total_qubits)

        @qml.qnode(self.device, interface="torch", diff_method="adjoint")
        def circuit(latent_inputs: torch.Tensor, weights: torch.Tensor):
            for wire in self.latent_wires:
                qml.Hadamard(wires=wire)
                qml.RZ(math.pi * latent_inputs[wire], wires=wire)
            qml.StronglyEntanglingLayers(weights, wires=self.wires)
            return [qml.expval(qml.PauliZ(wire)) for wire in self.wires]

        self.circuit = circuit

    def forward(self, latent: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        raw = self.circuit(latent, weights)
        if isinstance(raw, (list, tuple)):
            raw = torch.stack(list(raw))
        return ((raw + 1.0) / 2.0).to(dtype=torch.float32)


class HierarchicalQuantumWSIModel(nn.Module):
    def __init__(self, model_config: ModelConfig):
        super().__init__()
        self.model_config = model_config
        self.reducer = PennyLaneQuantumPairReducer(model_config)

        self.local_theta = nn.Parameter(
            0.05 * torch.randn(model_config.local_layers, model_config.total_qubits, 3)
        )
        self.global_theta = nn.Parameter(
            0.05 * torch.randn(model_config.global_layers, model_config.total_qubits, 3)
        )
        self.local_decoder_theta = nn.Parameter(
            0.05 * torch.randn(model_config.decoder_layers, model_config.total_qubits, 3)
        )
        self.global_decoder_theta = nn.Parameter(
            0.05 * torch.randn(model_config.decoder_layers, model_config.total_qubits, 3)
        )
        self.decoder = PennyLaneQuantumPairDecoder(model_config)
        self.classifier = nn.Linear(model_config.feature_dim, model_config.num_classes)

    @property
    def device(self) -> torch.device:
        return self.local_theta.device

    def node_feature_tensor(self, features: Any) -> torch.Tensor:
        if isinstance(features, torch.Tensor):
            return features.to(device=self.device, dtype=torch.float32)
        return torch.tensor(features, dtype=torch.float32, device=self.device)

    def forward(
        self,
        slide_sample: SlideSample,
        return_traces: bool = False,
    ) -> Dict[str, Any]:
        patch_nodes: List[GraphNode] = []
        patch_traces: List[Dict[str, Any]] = []
        reconstruction_losses: List[torch.Tensor] = []

        for patch in slide_sample.patches:
            if not patch.cells:
                continue
            patch_output = self.encode_patch(patch, return_traces=return_traces)
            patch_nodes.append(
                GraphNode(
                    features=patch_output.node.features,
                    coord=patch.patch_coord,
                    node_id=f"{patch.patch_name}:patch_feature",
                )
            )
            reconstruction_losses.extend(patch_output.reconstruction_losses)
            if return_traces:
                patch_traces.append(
                    {
                        "patch_name": patch.patch_name,
                        "levels": patch_output.traces,
                    }
                )

        if not patch_nodes:
            zero_feature = torch.zeros(self.model_config.feature_dim, device=self.device)
            logits = self.classifier(zero_feature)
            reconstruction_loss = torch.zeros((), dtype=torch.float32, device=self.device)
            output = {
                "slide_id": slide_sample.slide_id,
                "label": slide_sample.label,
                "feature": zero_feature,
                "logits": logits,
                "probabilities": torch.softmax(logits, dim=-1),
                "reconstruction_loss": reconstruction_loss,
            }
            if return_traces:
                output["patch_traces"] = patch_traces
                output["slide_traces"] = []
            return output

        slide_output = self._compress_nodes(
            nodes=patch_nodes,
            initial_level_index=2,
            return_traces=return_traces,
        )
        reconstruction_losses.extend(slide_output.reconstruction_losses)
        slide_feature = self.node_feature_tensor(slide_output.node.features)
        logits = self.classifier(slide_feature)
        if reconstruction_losses:
            reconstruction_loss = torch.stack(reconstruction_losses).mean()
        else:
            reconstruction_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        output = {
            "slide_id": slide_sample.slide_id,
            "label": slide_sample.label,
            "feature": slide_feature,
            "logits": logits,
            "probabilities": torch.softmax(logits, dim=-1),
            "reconstruction_loss": reconstruction_loss,
        }
        if return_traces:
            output["patch_traces"] = patch_traces
            output["slide_traces"] = slide_output.traces
        return output

    def encode_patch(
        self,
        patch: PatchSample,
        return_traces: bool = False,
    ) -> CompressionOutput:
        return self._compress_nodes(
            nodes=patch.cells,
            initial_level_index=1,
            return_traces=return_traces,
        )

    def _compress_nodes(
        self,
        nodes: Sequence[GraphNode],
        initial_level_index: int,
        return_traces: bool,
    ) -> CompressionOutput:
        current_nodes = list(nodes)
        traces: List[CompressionTrace] = []
        reconstruction_losses: List[torch.Tensor] = []
        level_index = initial_level_index

        while len(current_nodes) > 1:
            weights = self.local_theta if level_index == 1 else self.global_theta
            decoder_weights = self.local_decoder_theta if level_index == 1 else self.global_decoder_theta
            encoder_name = "theta_local" if level_index == 1 else "theta_global"
            pairs, passthrough = greedy_nearest_neighbor_pairs(current_nodes)

            next_nodes = [
                GraphNode(
                    features=self.node_feature_tensor(node.features),
                    coord=node.coord,
                    node_id=node.node_id,
                )
                for node in passthrough
            ]

            for pair_index, (node_a, node_b) in enumerate(pairs):
                feature_a = self.node_feature_tensor(node_a.features)
                feature_b = self.node_feature_tensor(node_b.features)
                compressed = self.reducer(feature_a, feature_b, weights)
                original_pair = torch.cat([feature_a, feature_b], dim=0)
                reconstructed_pair = self.decoder(compressed, decoder_weights)
                reconstruction_losses.append(F.mse_loss(reconstructed_pair, original_pair, reduction="mean"))
                next_nodes.append(
                    GraphNode(
                        features=compressed,
                        coord=midpoint(node_a.coord, node_b.coord),
                        node_id=f"level{level_index}:pair{pair_index}",
                    )
                )

            if return_traces:
                traces.append(
                    CompressionTrace(
                        level_index=level_index,
                        encoder_name=encoder_name,
                        input_nodes=len(current_nodes),
                        pair_count=len(pairs),
                        passthrough_count=len(passthrough),
                        output_nodes=len(next_nodes),
                    )
                )

            current_nodes = next_nodes
            level_index += 1

        final_node = current_nodes[0]
        return CompressionOutput(
            node=GraphNode(
                features=self.node_feature_tensor(final_node.features),
                coord=final_node.coord,
                node_id=final_node.node_id,
            ),
            traces=traces,
            reconstruction_losses=reconstruction_losses,
        )
