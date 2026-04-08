import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import (
    DEFAULT_FEATURE_ROOT,
    DEFAULT_SPLIT_CSV,
    SlidePatchDataset,
    SlidePatchSample,
    class_count_summary,
    collate_slide_patches,
)
from model import PatchQuantumSlideClassifier


DEFAULT_LOG_DIR = "/home/jy6923/Qgraph/results/third_take/internal/logs"
DEFAULT_MODEL_DIR = "/home/jy6923/Qgraph/results/third_take/internal/model"


def optional_int(value: Optional[str]):
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in {"none", "null", "all"}:
        return None
    return int(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Third take: patch-aware hybrid quantum-classical classifier")
    parser.add_argument("--mode", choices=["inspect", "train"], default="inspect")
    parser.add_argument("--split-csv", default=DEFAULT_SPLIT_CSV)
    parser.add_argument("--feature-root", default=DEFAULT_FEATURE_ROOT)
    parser.add_argument("--feature-prefix", default="subtree_h2_")
    parser.add_argument("--inspect-split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--inspect-slides", type=int, default=1)
    parser.add_argument("--max-slides", type=optional_int, default=None)
    parser.add_argument("--max-patches-per-slide", type=optional_int, default=16)
    parser.add_argument("--max-cells-per-patch", type=optional_int, default=None)
    parser.add_argument("--backend", default="lightning.qubit")
    parser.add_argument("--entangling-layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", "--lr", dest="learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--cell-hidden-dim", type=int, default=64)
    parser.add_argument("--cell-attention-dim", type=int, default=64)
    parser.add_argument("--patch-attention-dim", type=int, default=64)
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


def build_dataset(args: argparse.Namespace, split: Optional[str], max_slides: Optional[int]) -> SlidePatchDataset:
    return SlidePatchDataset(
        split_csv=args.split_csv,
        feature_root=args.feature_root,
        feature_prefix=args.feature_prefix,
        split=split,
        max_slides=max_slides,
        max_patches_per_slide=args.max_patches_per_slide,
        max_cells_per_patch=args.max_cells_per_patch,
    )


def build_model(args: argparse.Namespace) -> PatchQuantumSlideClassifier:
    return PatchQuantumSlideClassifier(
        input_dim=10,
        cell_hidden_dim=args.cell_hidden_dim,
        cell_attention_dim=args.cell_attention_dim,
        patch_attention_dim=args.patch_attention_dim,
        backend=args.backend,
        entangling_layers=args.entangling_layers,
        classifier_hidden_dim1=args.hidden_dim1,
        classifier_hidden_dim2=args.hidden_dim2,
        dropout=args.dropout,
        seed=args.seed,
    )


def inspect(args: argparse.Namespace) -> None:
    dataset = build_dataset(args, split=args.inspect_split, max_slides=args.inspect_slides)
    model = build_model(args)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_slide_patches)

    inspected = 0
    for batch in loader:
        sample = batch[0]
        output = model.forward_from_patches(sample.patches)
        emit_json(
            {
                "slide_id": sample.slide_id,
                "patient_id": sample.patient_id,
                "split": sample.split,
                "label": sample.label,
                "num_patches": len(sample.patches),
                "patch_sizes": [int(patch.shape[0]) for patch in sample.patches],
                "slide_dim": int(output["slide_embedding"].shape[0]),
                "patch_embedding_dim": int(model.slide_dim),
                "first_5_values": [float(value) for value in output["slide_embedding"][:5].tolist()],
                "patch_attention": [float(value) for value in output["patch_attention"].tolist()],
            }
        )
        inspected += 1
        if inspected >= args.inspect_slides:
            return


def compute_class_weights(dataset: SlidePatchDataset, mode: str) -> Optional[torch.Tensor]:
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
    model: PatchQuantumSlideClassifier,
    batch: Sequence[SlidePatchSample],
) -> Tuple[torch.Tensor, torch.Tensor]:
    logits_list: List[torch.Tensor] = []
    labels_list: List[int] = []
    for sample in batch:
        output = model.forward_from_patches(sample.patches)
        logits_list.append(output["logits"])
        labels_list.append(sample.label)
    logits = torch.stack(logits_list, dim=0)
    labels = torch.tensor(labels_list, dtype=torch.long)
    return logits, labels


def evaluate(
    model: PatchQuantumSlideClassifier,
    loader: DataLoader,
    class_weights: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_count = 0
    targets_all: List[int] = []
    probs_all: List[float] = []

    with torch.no_grad():
        for batch in loader:
            logits, labels = forward_batch(model, batch)
            loss = F.cross_entropy(logits, labels, weight=class_weights)
            total_loss += float(loss.item()) * int(labels.shape[0])
            total_count += int(labels.shape[0])
            probs = torch.softmax(logits, dim=-1)[:, 1]
            targets_all.extend(int(value) for value in labels.tolist())
            probs_all.extend(float(value) for value in probs.tolist())

    mean_loss = total_loss / max(total_count, 1)
    metrics = {"loss": mean_loss}
    metrics.update(classification_metrics(targets_all, probs_all))
    return metrics


def train(args: argparse.Namespace, runtime_config: Dict[str, Optional[int]]) -> None:
    train_dataset = build_dataset(args, split="train", max_slides=args.max_slides)
    val_dataset = build_dataset(args, split="val", max_slides=args.max_slides)
    test_dataset = build_dataset(args, split="test", max_slides=args.max_slides)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_slide_patches)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_slide_patches)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_slide_patches)

    model = build_model(args)
    class_weights = compute_class_weights(train_dataset, args.class_weighting)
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
    log_path = log_dir / f"third_take_train_{timestamp}.jsonl"
    best_model_path = model_dir / f"third_take_{timestamp}_best.pt"
    last_model_path = model_dir / f"third_take_{timestamp}_last.pt"

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    completed_epochs = 0
    stopped_early = False

    with open(log_path, "w", encoding="utf-8") as log_handle:
        emit_log(
            log_handle,
            {
                "event": "run_started",
                "timestamp": timestamp,
                "train_size": len(train_dataset),
                "val_size": len(val_dataset),
                "test_size": len(test_dataset),
                "train_label_counts": train_label_counts,
                "class_weighting": args.class_weighting,
                "class_weights": None if class_weights is None else [float(value) for value in class_weights.tolist()],
                "feature_root": args.feature_root,
                "feature_prefix": args.feature_prefix,
                "backend": args.backend,
                "entangling_layers": args.entangling_layers,
                "cell_hidden_dim": args.cell_hidden_dim,
                "cell_attention_dim": args.cell_attention_dim,
                "patch_attention_dim": args.patch_attention_dim,
                "hidden_dim1": args.hidden_dim1,
                "hidden_dim2": args.hidden_dim2,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "max_patches_per_slide": args.max_patches_per_slide,
                "max_cells_per_patch": args.max_cells_per_patch,
                "cpu_threads": runtime_config["cpu_threads"],
                "cpu_interops": runtime_config["cpu_interops"],
                "early_stop_patience": args.early_stop_patience,
                "early_stop_min_delta": args.early_stop_min_delta,
                "log_path": str(log_path),
                "best_model_path": str(best_model_path),
                "last_model_path": str(last_model_path),
            },
        )

        for epoch in range(1, args.epochs + 1):
            completed_epochs = epoch
            model.train()
            total_loss = 0.0
            total_count = 0
            targets_all: List[int] = []
            probs_all: List[float] = []

            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                logits, labels = forward_batch(model, batch)
                loss = F.cross_entropy(logits, labels, weight=class_weights)
                loss.backward()
                optimizer.step()

                total_loss += float(loss.item()) * int(labels.shape[0])
                total_count += int(labels.shape[0])
                probs = torch.softmax(logits.detach(), dim=-1)[:, 1]
                targets_all.extend(int(value) for value in labels.tolist())
                probs_all.extend(float(value) for value in probs.tolist())

            train_metrics = {"loss": total_loss / max(total_count, 1)}
            train_metrics.update(classification_metrics(targets_all, probs_all))
            val_metrics = evaluate(model, val_loader, class_weights=class_weights)

            improved = val_metrics["loss"] < (best_val_loss - args.early_stop_min_delta)
            if improved:
                best_val_loss = val_metrics["loss"]
                best_epoch = epoch
                epochs_without_improvement = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "epoch": epoch,
                        "val_loss": best_val_loss,
                        "args": vars(args),
                    },
                    best_model_path,
                )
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
            else:
                epochs_without_improvement += 1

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
                    "early_stop_counter": epochs_without_improvement,
                    "improved": improved,
                },
            )

            if epochs_without_improvement >= args.early_stop_patience:
                stopped_early = True
                emit_log(
                    log_handle,
                    {
                        "event": "early_stop_triggered",
                        "timestamp": timestamp,
                        "epoch": epoch,
                        "best_epoch": best_epoch,
                        "best_val_loss": best_val_loss,
                        "early_stop_counter": epochs_without_improvement,
                    },
                )
                break

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": completed_epochs,
                "stopped_early": stopped_early,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "args": vars(args),
            },
            last_model_path,
        )

        if best_model_path.exists():
            best_payload = torch.load(best_model_path, map_location="cpu")
            model.load_state_dict(best_payload["model_state_dict"])

        test_metrics = evaluate(model, test_loader, class_weights=class_weights)
        emit_log(
            log_handle,
            {
                "event": "run_finished",
                "timestamp": timestamp,
                "completed_epochs": completed_epochs,
                "stopped_early": stopped_early,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "test_loss": test_metrics["loss"],
                "test_accuracy": test_metrics["accuracy"],
                "test_auroc": test_metrics["auroc"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1"],
                "test_auprc": test_metrics["auprc"],
                "evaluated_checkpoint": "best" if best_model_path.exists() else "last",
                "best_model_path": str(best_model_path),
                "last_model_path": str(last_model_path),
            },
        )


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    runtime_config = configure_torch_runtime(args.cpu_threads, args.cpu_interops)

    if args.mode == "inspect":
        inspect(args)
        return
    train(args, runtime_config)


if __name__ == "__main__":
    main()
