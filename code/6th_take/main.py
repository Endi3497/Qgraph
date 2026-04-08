import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import (
    DEFAULT_GRAPH_ROOT,
    DEFAULT_SELECTED_ROOT,
    DEFAULT_SPLIT_CSV,
    SelectedSubgraphDataset,
    SlideSubgraphSample,
    class_count_summary,
    collate_selected_subgraphs,
)
from model import SubgraphQuantumABMILClassifier


DEFAULT_LOG_DIR = "/home/jy6923/Qgraph/results/6th_take/internal/logs"
DEFAULT_MODEL_DIR = "/home/jy6923/Qgraph/results/6th_take/internal/model"


def optional_int(value: Optional[str]):
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in {"none", "null", "all"}:
        return None
    return int(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TorchQuantum version of the 6th take with final trainable RX/RY rotations"
    )
    parser.add_argument("--mode", choices=["inspect", "train"], default="inspect")
    parser.add_argument("--split-csv", default=DEFAULT_SPLIT_CSV)
    parser.add_argument("--selected-root", default=DEFAULT_SELECTED_ROOT)
    parser.add_argument("--graph-root", default=DEFAULT_GRAPH_ROOT)
    parser.add_argument("--feature-source", choices=["raw", "subgraph"], default="subgraph")
    parser.add_argument("--feature-prefix", default="subtree_h2_")
    parser.add_argument("--inspect-split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--inspect-slides", type=int, default=1)
    parser.add_argument("--max-slides", type=optional_int, default=None)
    parser.add_argument("--max-subgraphs", type=optional_int, default=16)
    parser.add_argument("--max-cells-per-subgraph", type=optional_int, default=None)
    parser.add_argument("--num-neighbors", type=int, default=30)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--final-rotation", choices=["none", "rxry"], default="rxry")
    parser.add_argument("--final-rotation-init-scale", type=float, default=0.02)
    parser.add_argument(
        "--distance-normalization",
        choices=["local_median", "global_scale"],
        default="local_median",
    )
    parser.add_argument("--distance-weight-mode", choices=["inverse", "gaussian", "direct"], default="inverse")
    parser.add_argument("--distance-scale", type=float, default=16384.0)
    parser.add_argument("--distance-beta", type=float, default=1.0)
    parser.add_argument("--edge-pooling", choices=["mean", "attention", "max"], default="mean")
    parser.add_argument("--edge-attention-dim", type=int, default=64)
    parser.add_argument("--subgraph-attention-dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", "--lr", dest="learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--hidden-dim1", "--hidden-size1", dest="hidden_dim1", type=int, default=128)
    parser.add_argument("--hidden-dim2", "--hidden-size2", dest="hidden_dim2", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--cpu-threads", type=optional_int, default=None)
    parser.add_argument("--cpu-interops", type=optional_int, default=None)
    parser.add_argument("--class-weighting", choices=["none", "balanced"], default="balanced")
    parser.add_argument("--early-stop-patience", type=int, default=50)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--log-dir", default=DEFAULT_LOG_DIR)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def configure_torch_runtime(cpu_threads: Optional[int], cpu_interops: Optional[int]) -> Dict[str, Optional[int]]:
    applied_threads: Optional[int] = None
    applied_interops: Optional[int] = None
    if cpu_threads is not None:
        torch.set_num_threads(cpu_threads)
        applied_threads = torch.get_num_threads()
    if cpu_interops is not None:
        try:
            torch.set_num_interop_threads(cpu_interops)
            applied_interops = torch.get_num_interop_threads()
        except RuntimeError:
            applied_interops = torch.get_num_interop_threads()
    return {
        "cpu_threads": applied_threads,
        "cpu_interops": applied_interops,
    }


def emit_json(payload: Dict) -> None:
    print(json.dumps(payload))


def emit_log(log_handle, payload: Dict) -> None:
    line = json.dumps(payload)
    print(line)
    log_handle.write(line + "\n")
    log_handle.flush()


def build_dataset(args: argparse.Namespace, split: Optional[str], max_slides: Optional[int]) -> SelectedSubgraphDataset:
    return SelectedSubgraphDataset(
        split_csv=args.split_csv,
        selected_root=args.selected_root,
        graph_root=args.graph_root,
        feature_source=args.feature_source,
        feature_prefix=args.feature_prefix,
        split=split,
        max_slides=max_slides,
        max_subgraphs=args.max_subgraphs,
        num_neighbors=args.num_neighbors,
        max_cells_per_subgraph=args.max_cells_per_subgraph,
    )


def build_model(args: argparse.Namespace) -> SubgraphQuantumABMILClassifier:
    return SubgraphQuantumABMILClassifier(
        feature_dim=10,
        edge_pooling=args.edge_pooling,
        edge_attention_dim=args.edge_attention_dim,
        subgraph_attention_dim=args.subgraph_attention_dim,
        classifier_hidden_dim1=args.hidden_dim1,
        classifier_hidden_dim2=args.hidden_dim2,
        dropout=args.dropout,
        final_rotation=args.final_rotation,
        final_rotation_init_scale=args.final_rotation_init_scale,
        distance_normalization=args.distance_normalization,
        distance_weight_mode=args.distance_weight_mode,
        distance_scale=args.distance_scale,
        distance_beta=args.distance_beta,
    )


def sample_to_device(
    sample: SlideSubgraphSample,
    device: torch.device,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], int]:
    return (
        [tensor.to(device=device, dtype=torch.float32) for tensor in sample.subgraph_features],
        [tensor.to(device=device, dtype=torch.float32) for tensor in sample.subgraph_coords],
        [tensor.to(device=device, dtype=torch.long) for tensor in sample.subgraph_edge_indices],
        sample.label,
    )


def inspect(args: argparse.Namespace, device: torch.device) -> None:
    dataset = build_dataset(args, split=args.inspect_split, max_slides=args.inspect_slides)
    model = build_model(args).to(device)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_selected_subgraphs)

    inspected = 0
    for batch in loader:
        sample = batch[0]
        features, coords, edge_indices, _ = sample_to_device(sample, device)
        output = model.forward_from_subgraphs(features, coords, edge_indices)

        first_relation_weights = []
        if output["cell_relation_weights"]:
            first_relation_weights = [
                float(value)
                for value in output["cell_relation_weights"][0][:10].detach().cpu().tolist()
            ]
        first_edge_attention = []
        if output["edge_attention_weights"]:
            first_edge_attention = [
                float(value)
                for value in output["edge_attention_weights"][0][:10].detach().cpu().tolist()
            ]

        emit_json(
            {
                "slide_id": sample.slide_id,
                "patient_id": sample.patient_id,
                "split": sample.split,
                "label": sample.label,
                "device": str(device),
                "num_subgraphs": len(sample.subgraph_features),
                "subgraph_cell_counts": [int(tensor.shape[0]) for tensor in sample.subgraph_features],
                "subgraph_edge_counts": [int(tensor.shape[0]) for tensor in sample.subgraph_edge_indices],
                "subgraph_pair_counts": [
                    int(value) for value in output["subgraph_pair_counts"].detach().cpu().tolist()
                ],
                "patient_dim": int(output["patient_embedding"].shape[0]),
                "subgraph_embedding_dim": int(model.patient_dim),
                "cluster_ids": sample.cluster_ids,
                "subgraph_files": sample.subgraph_files,
                "first_5_patient_values": [
                    float(value) for value in output["patient_embedding"][:5].detach().cpu().tolist()
                ],
                "first_10_subgraph_attention": [
                    float(value) for value in output["subgraph_attention"][:10].detach().cpu().tolist()
                ],
                "first_subgraph_first10_relation_weights": first_relation_weights,
                "first_subgraph_first10_edge_attention": first_edge_attention,
            }
        )
        inspected += 1
        if inspected >= args.inspect_slides:
            return


def compute_class_weights(dataset: SelectedSubgraphDataset, mode: str, device: torch.device) -> Optional[torch.Tensor]:
    if mode == "none":
        return None
    counts = class_count_summary(dataset)
    neg_count = float(counts.get("0", 0))
    pos_count = float(counts.get("1", 0))
    if neg_count <= 0 or pos_count <= 0:
        return None
    total = neg_count + pos_count
    weights = torch.tensor(
        [
            total / (2.0 * neg_count),
            total / (2.0 * pos_count),
        ],
        dtype=torch.float32,
        device=device,
    )
    return weights


def binary_auroc(targets: Sequence[int], scores: Sequence[float]) -> float:
    n = len(targets)
    if n == 0:
        return 0.0
    pairs = sorted(zip(scores, targets), key=lambda item: item[0])
    n_pos = sum(targets)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0

    rank_sum_pos = 0.0
    index = 0
    while index < n:
        tie_end = index + 1
        while tie_end < n and pairs[tie_end][0] == pairs[index][0]:
            tie_end += 1
        avg_rank = (index + 1 + tie_end) / 2.0
        pos_in_tie = sum(label for _, label in pairs[index:tie_end])
        rank_sum_pos += avg_rank * pos_in_tie
        index = tie_end

    return (rank_sum_pos - (n_pos * (n_pos + 1) / 2.0)) / (n_pos * n_neg)


def binary_auprc(targets: Sequence[int], scores: Sequence[float]) -> float:
    n_pos = sum(targets)
    if n_pos == 0:
        return 0.0
    ranked = sorted(zip(scores, targets), key=lambda item: item[0], reverse=True)
    tp = 0
    fp = 0
    precision_sum = 0.0
    for _, label in ranked:
        if label == 1:
            tp += 1
            precision_sum += tp / (tp + fp)
        else:
            fp += 1
    return precision_sum / n_pos


def classification_metrics(targets: Sequence[int], positive_probs: Sequence[float]) -> Dict[str, float]:
    if not targets:
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "auroc": 0.0,
            "auprc": 0.0,
        }

    predictions = [1 if score >= 0.5 else 0 for score in positive_probs]
    tp = sum(1 for pred, tgt in zip(predictions, targets) if pred == 1 and tgt == 1)
    tn = sum(1 for pred, tgt in zip(predictions, targets) if pred == 0 and tgt == 0)
    fp = sum(1 for pred, tgt in zip(predictions, targets) if pred == 1 and tgt == 0)
    fn = sum(1 for pred, tgt in zip(predictions, targets) if pred == 0 and tgt == 1)
    total = len(targets)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auroc": binary_auroc(targets, positive_probs),
        "auprc": binary_auprc(targets, positive_probs),
    }


def forward_batch(
    model: SubgraphQuantumABMILClassifier,
    batch: Sequence[SlideSubgraphSample],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    logits_list: List[torch.Tensor] = []
    labels_list: List[int] = []
    for sample in batch:
        features, coords, edge_indices, label = sample_to_device(sample, device)
        output = model.forward_from_subgraphs(features, coords, edge_indices)
        logits_list.append(output["logits"])
        labels_list.append(label)
    logits = torch.stack(logits_list, dim=0)
    labels = torch.tensor(labels_list, dtype=torch.long, device=device)
    return logits, labels


def evaluate(
    model: SubgraphQuantumABMILClassifier,
    loader: DataLoader,
    device: torch.device,
    class_weights: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_count = 0
    targets_all: List[int] = []
    probs_all: List[float] = []

    with torch.no_grad():
        for batch in loader:
            logits, labels = forward_batch(model, batch, device)
            loss = F.cross_entropy(logits, labels, weight=class_weights)
            total_loss += float(loss.item()) * int(labels.shape[0])
            total_count += int(labels.shape[0])
            probs = torch.softmax(logits, dim=-1)[:, 1]
            targets_all.extend(int(value) for value in labels.detach().cpu().tolist())
            probs_all.extend(float(value) for value in probs.detach().cpu().tolist())

    mean_loss = total_loss / max(total_count, 1)
    metrics = {"loss": mean_loss}
    metrics.update(classification_metrics(targets_all, probs_all))
    return metrics


def train(args: argparse.Namespace, runtime_config: Dict[str, Optional[int]], device: torch.device) -> None:
    train_dataset = build_dataset(args, split="train", max_slides=args.max_slides)
    val_dataset = build_dataset(args, split="val", max_slides=args.max_slides)
    test_dataset = build_dataset(args, split="test", max_slides=args.max_slides)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_selected_subgraphs)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_selected_subgraphs)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_selected_subgraphs)

    model = build_model(args).to(device)
    class_weights = compute_class_weights(train_dataset, args.class_weighting, device=device)
    train_label_counts = class_count_summary(train_dataset)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(args.log_dir)
    model_dir = Path(args.model_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"sixth_take_train_{timestamp}.jsonl"
    best_model_path = model_dir / f"sixth_take_{timestamp}_best.pt"
    last_model_path = model_dir / f"sixth_take_{timestamp}_last.pt"

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    early_stop_counter = 0

    run_started = {
        "event": "run_started",
        "timestamp": timestamp,
        "device": str(device),
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
        "train_label_counts": train_label_counts,
        "class_weighting": args.class_weighting,
        "class_weights": class_weights.detach().cpu().tolist() if class_weights is not None else None,
        "selected_root": args.selected_root,
        "graph_root": args.graph_root,
        "feature_source": args.feature_source,
        "feature_prefix": args.feature_prefix,
        "edge_pooling": args.edge_pooling,
        "edge_attention_dim": args.edge_attention_dim,
        "subgraph_attention_dim": args.subgraph_attention_dim,
        "final_rotation": args.final_rotation,
        "final_rotation_init_scale": args.final_rotation_init_scale,
        "hidden_dim1": args.hidden_dim1,
        "hidden_dim2": args.hidden_dim2,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "max_subgraphs": args.max_subgraphs,
        "max_cells_per_subgraph": args.max_cells_per_subgraph,
        "num_neighbors": args.num_neighbors,
        "distance_normalization": args.distance_normalization,
        "distance_weight_mode": args.distance_weight_mode,
        "distance_scale": args.distance_scale,
        "distance_beta": args.distance_beta,
        "cpu_threads": runtime_config.get("cpu_threads"),
        "cpu_interops": runtime_config.get("cpu_interops"),
        "early_stop_patience": args.early_stop_patience,
        "early_stop_min_delta": args.early_stop_min_delta,
        "log_path": str(log_path),
        "best_model_path": str(best_model_path),
        "last_model_path": str(last_model_path),
    }

    with log_path.open("w", encoding="utf-8") as log_handle:
        emit_log(log_handle, run_started)

        for epoch in range(1, args.epochs + 1):
            model.train()
            epoch_loss = 0.0
            total_count = 0
            targets_all: List[int] = []
            probs_all: List[float] = []

            for batch in train_loader:
                logits, labels = forward_batch(model, batch, device)
                loss = F.cross_entropy(logits, labels, weight=class_weights)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                batch_size = int(labels.shape[0])
                epoch_loss += float(loss.item()) * batch_size
                total_count += batch_size
                probs = torch.softmax(logits, dim=-1)[:, 1]
                targets_all.extend(int(value) for value in labels.detach().cpu().tolist())
                probs_all.extend(float(value) for value in probs.detach().cpu().tolist())

            train_metrics = {"loss": epoch_loss / max(total_count, 1)}
            train_metrics.update(classification_metrics(targets_all, probs_all))
            val_metrics = evaluate(model, val_loader, device=device, class_weights=class_weights)

            improved = val_metrics["loss"] < (best_val_loss - args.early_stop_min_delta)
            if improved:
                best_val_loss = val_metrics["loss"]
                best_epoch = epoch
                best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
                torch.save(best_state, best_model_path)
                emit_log(
                    log_handle,
                    {
                        "event": "best_model_saved",
                        "timestamp": timestamp,
                        "epoch": epoch,
                        "val_loss": best_val_loss,
                        "path": str(best_model_path),
                    },
                )
                early_stop_counter = 0
            else:
                early_stop_counter += 1

            emit_log(
                log_handle,
                {
                    "event": "epoch_end",
                    "timestamp": timestamp,
                    "epoch": epoch,
                    "train_loss": train_metrics["loss"],
                    "train_accuracy": train_metrics["accuracy"],
                    "train_auroc": train_metrics["auroc"],
                    "train_precision": train_metrics["precision"],
                    "train_recall": train_metrics["recall"],
                    "train_f1": train_metrics["f1"],
                    "train_auprc": train_metrics["auprc"],
                    "val_loss": val_metrics["loss"],
                    "val_accuracy": val_metrics["accuracy"],
                    "val_auroc": val_metrics["auroc"],
                    "val_precision": val_metrics["precision"],
                    "val_recall": val_metrics["recall"],
                    "val_f1": val_metrics["f1"],
                    "val_auprc": val_metrics["auprc"],
                    "early_stop_counter": early_stop_counter,
                    "improved": improved,
                },
            )

            if early_stop_counter >= args.early_stop_patience:
                emit_log(
                    log_handle,
                    {
                        "event": "early_stop_triggered",
                        "timestamp": timestamp,
                        "epoch": epoch,
                        "best_epoch": best_epoch,
                        "best_val_loss": best_val_loss,
                        "early_stop_counter": early_stop_counter,
                    },
                )
                break

        torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, last_model_path)

        if best_state is not None:
            model.load_state_dict(best_state)

        test_metrics = evaluate(model, test_loader, device=device, class_weights=class_weights)
        emit_log(
            log_handle,
            {
                "event": "run_finished",
                "timestamp": timestamp,
                "completed_epochs": epoch,
                "stopped_early": early_stop_counter >= args.early_stop_patience,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "test_loss": test_metrics["loss"],
                "test_accuracy": test_metrics["accuracy"],
                "test_auroc": test_metrics["auroc"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1"],
                "test_auprc": test_metrics["auprc"],
                "evaluated_checkpoint": "best" if best_state is not None else "last",
                "best_model_path": str(best_model_path),
                "last_model_path": str(last_model_path),
            },
        )


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    runtime_config = configure_torch_runtime(args.cpu_threads, args.cpu_interops)
    device = resolve_device(args.device)
    if args.mode == "inspect":
        inspect(args, device=device)
    else:
        train(args, runtime_config, device=device)


if __name__ == "__main__":
    main()
