import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from qekme_data import (
    DEFAULT_FEATURE_ROOT,
    DEFAULT_SPLIT_CSV,
    PatientRowsDataset,
    collate_patient_rows,
    parse_feature_depth,
)
from qekme_model import MLPClassifier, QEKMEFeatureExtractor


DEFAULT_CACHE_PATH = "/home/jy6923/Qgraph/results/second_take/internal/cache/qekme_fold0_subtree_h2_ent1_ru3_meanstd.pt"
DEFAULT_LOG_DIR = "/home/jy6923/Qgraph/results/second_take/internal/logs"
DEFAULT_MODEL_DIR = "/home/jy6923/Qgraph/results/second_take/internal/model"


def optional_int(value: Optional[str]):
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in {"none", "null", "all"}:
        return None
    return int(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QEKME hybrid quantum-classical patient classifier")
    parser.add_argument("--mode", choices=["inspect", "precompute", "train"], default="inspect")
    parser.add_argument("--split-csv", default=DEFAULT_SPLIT_CSV)
    parser.add_argument("--feature-root", default=DEFAULT_FEATURE_ROOT)
    parser.add_argument("--feature-prefix", default="subtree_h2_")
    parser.add_argument("--cache-path", default=DEFAULT_CACHE_PATH)
    parser.add_argument("--inspect-split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--inspect-slides", type=int, default=1)
    parser.add_argument("--precompute-splits", nargs="*", default=["train", "val", "test"])
    parser.add_argument("--max-slides", type=optional_int, default=None)
    parser.add_argument("--max-patches-per-slide", type=optional_int, default=None)
    parser.add_argument("--max-rows-per-patient", type=optional_int, default=None)
    parser.add_argument("--backend", default="lightning.qubit")
    parser.add_argument("--entangling-layers", type=int, default=1)
    parser.add_argument("--reupload-layers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", "--lr", dest="learning_rate", type=float, default=1e-3)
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


def save_precompute_cache(cache_path: Path, cache_records: List[Dict], metadata: Dict) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    torch.save(
        {
            "records": cache_records,
            "metadata": metadata,
        },
        temp_path,
    )
    os.replace(temp_path, cache_path)


def build_rows_dataset(args: argparse.Namespace, split: Optional[str], max_slides: Optional[int]) -> PatientRowsDataset:
    return PatientRowsDataset(
        split_csv=args.split_csv,
        feature_root=args.feature_root,
        feature_prefix=args.feature_prefix,
        split=split,
        max_slides=max_slides,
        max_patches_per_slide=args.max_patches_per_slide,
        max_rows_per_patient=args.max_rows_per_patient,
    )


def inspect(args: argparse.Namespace) -> None:
    dataset = build_rows_dataset(args, split=args.inspect_split, max_slides=args.inspect_slides)
    extractor = QEKMEFeatureExtractor(
        num_qubits=10,
        backend=args.backend,
        entangling_layers=args.entangling_layers,
        reupload_layers=args.reupload_layers,
        seed=args.seed,
    )

    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_patient_rows)
    inspected = 0
    for batch in loader:
        sample = batch[0]
        embedding = extractor.aggregate_patient(sample.rows)
        emit_json(
            {
                "slide_id": sample.slide_id,
                "patient_id": sample.patient_id,
                "split": sample.split,
                "label": sample.label,
                "num_rows": int(sample.rows.shape[0]),
                "row_feature_dim": int(sample.rows.shape[1]) if sample.rows.ndim == 2 else 0,
                "qekme_dim": int(embedding.shape[0]),
                "first_5_values": [float(value) for value in embedding[:5].tolist()],
            }
        )
        inspected += 1
        if inspected >= args.inspect_slides:
            return


def precompute_embeddings(args: argparse.Namespace) -> None:
    extractor = QEKMEFeatureExtractor(
        num_qubits=10,
        backend=args.backend,
        entangling_layers=args.entangling_layers,
        reupload_layers=args.reupload_layers,
        seed=args.seed,
    )
    cache_records: List[Dict] = []
    cache_path = Path(args.cache_path)
    metadata = {
        "split_csv": args.split_csv,
        "feature_root": args.feature_root,
        "feature_prefix": args.feature_prefix,
        "feature_depth": parse_feature_depth(args.feature_prefix),
        "input_normalization": "z = clip(x_h / 2^h, 0, 1)",
        "angle_mapping": "theta = pi * z",
        "backend": args.backend,
        "qekme_dim": extractor.output_dim,
        "row_qekme_dim": extractor.row_output_dim,
        "patient_aggregation": "mean_std",
        "num_qubits": extractor.num_qubits,
        "entangling_layers": extractor.entangling_layers,
        "reupload_layers": extractor.reupload_layers,
        "seed": args.seed,
    }
    save_precompute_cache(cache_path, cache_records, metadata)

    for split in args.precompute_splits:
        dataset = build_rows_dataset(args, split=split, max_slides=args.max_slides)
        loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_patient_rows)
        for index, batch in enumerate(loader, start=1):
            sample = batch[0]
            embedding = extractor.aggregate_patient(sample.rows)
            cache_records.append(
                {
                    "slide_id": sample.slide_id,
                    "patient_id": sample.patient_id,
                    "split": sample.split,
                    "label": sample.label,
                    "num_rows": int(sample.rows.shape[0]),
                    "embedding": embedding.cpu(),
                }
            )
            save_precompute_cache(cache_path, cache_records, metadata)
            emit_json(
                {
                    "event": "precompute_progress",
                    "split": split,
                    "index": index,
                    "slide_id": sample.slide_id,
                    "num_rows": int(sample.rows.shape[0]),
                    "saved_records": len(cache_records),
                    "cache_path": str(cache_path),
                }
            )

    emit_json(
        {
            "event": "precompute_finished",
            "cache_path": str(cache_path),
            "num_records": len(cache_records),
            "qekme_dim": extractor.output_dim,
        }
    )


def load_cached_tensors(cache_path: str, split: str) -> TensorDataset:
    payload = torch.load(cache_path, map_location="cpu")
    qekme_dim = int(payload.get("metadata", {}).get("qekme_dim", 110))
    records = [record for record in payload["records"] if record["split"] == split]
    if not records:
        return TensorDataset(torch.empty((0, qekme_dim), dtype=torch.float32), torch.empty((0,), dtype=torch.long))

    features = torch.stack([record["embedding"].to(dtype=torch.float32) for record in records], dim=0)
    labels = torch.tensor([int(record["label"]) for record in records], dtype=torch.long)
    return TensorDataset(features, labels)


def compute_class_weights(dataset: TensorDataset, mode: str) -> Optional[torch.Tensor]:
    if mode == "none":
        return None

    if len(dataset) == 0:
        return None

    labels = dataset.tensors[1]
    num_classes = 2
    counts = torch.bincount(labels, minlength=num_classes).to(dtype=torch.float32)
    if torch.any(counts <= 0):
        return None

    total = float(labels.shape[0])
    weights = total / (num_classes * counts)
    return weights.to(dtype=torch.float32)


def class_count_summary(dataset: TensorDataset) -> Dict[str, int]:
    if len(dataset) == 0:
        return {"0": 0, "1": 0}
    labels = dataset.tensors[1]
    counts = torch.bincount(labels, minlength=2)
    return {"0": int(counts[0].item()), "1": int(counts[1].item())}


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


def evaluate(
    classifier: MLPClassifier,
    loader: DataLoader,
    class_weights: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    classifier.eval()
    total_loss = 0.0
    total_count = 0
    targets_all: List[int] = []
    probs_all: List[float] = []

    with torch.no_grad():
        for features, labels in loader:
            logits = classifier(features)
            loss_weights = None if class_weights is None else class_weights.to(logits.device)
            loss = F.cross_entropy(logits, labels, weight=loss_weights)
            total_loss += float(loss.item()) * int(labels.shape[0])
            total_count += int(labels.shape[0])
            probs = torch.softmax(logits, dim=-1)[:, 1]
            targets_all.extend(int(value) for value in labels.tolist())
            probs_all.extend(float(value) for value in probs.tolist())

    mean_loss = total_loss / max(total_count, 1)
    metrics = {"loss": mean_loss}
    metrics.update(classification_metrics(targets_all, probs_all))
    return metrics


def train_classifier(args: argparse.Namespace, runtime_config: Dict[str, Optional[int]]) -> None:
    cache_path = Path(args.cache_path)
    if not cache_path.exists():
        raise FileNotFoundError(f"Cache not found: {cache_path}. Run --mode precompute first.")

    train_dataset = load_cached_tensors(str(cache_path), split="train")
    val_dataset = load_cached_tensors(str(cache_path), split="val")
    test_dataset = load_cached_tensors(str(cache_path), split="test")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    input_dim = int(train_dataset.tensors[0].shape[1]) if len(train_dataset) > 0 else int(val_dataset.tensors[0].shape[1])

    classifier = MLPClassifier(
        input_dim=input_dim,
        hidden_dim1=args.hidden_dim1,
        hidden_dim2=args.hidden_dim2,
        dropout=args.dropout,
        num_classes=2,
    )
    class_weights = compute_class_weights(train_dataset, args.class_weighting)
    train_label_counts = class_count_summary(train_dataset)
    optimizer = torch.optim.Adam(
        classifier.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(args.log_dir)
    model_dir = Path(args.model_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"qekme_train_{timestamp}.jsonl"
    best_model_path = model_dir / f"qekme_classifier_{timestamp}_best.pt"
    last_model_path = model_dir / f"qekme_classifier_{timestamp}_last.pt"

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
                "cache_path": str(cache_path),
                "train_size": len(train_dataset),
                "val_size": len(val_dataset),
                "test_size": len(test_dataset),
                "input_dim": input_dim,
                "train_label_counts": train_label_counts,
                "class_weighting": args.class_weighting,
                "class_weights": None if class_weights is None else [float(value) for value in class_weights.tolist()],
                "entangling_layers": args.entangling_layers,
                "reupload_layers": args.reupload_layers,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "hidden_dim1": args.hidden_dim1,
                "hidden_dim2": args.hidden_dim2,
                "dropout": args.dropout,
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
            classifier.train()
            total_loss = 0.0
            total_count = 0
            targets_all: List[int] = []
            probs_all: List[float] = []

            for features, labels in train_loader:
                optimizer.zero_grad(set_to_none=True)
                logits = classifier(features)
                loss_weights = None if class_weights is None else class_weights.to(logits.device)
                loss = F.cross_entropy(logits, labels, weight=loss_weights)
                loss.backward()
                optimizer.step()

                total_loss += float(loss.item()) * int(labels.shape[0])
                total_count += int(labels.shape[0])
                probs = torch.softmax(logits.detach(), dim=-1)[:, 1]
                targets_all.extend(int(value) for value in labels.tolist())
                probs_all.extend(float(value) for value in probs.tolist())

            train_metrics = {"loss": total_loss / max(total_count, 1)}
            train_metrics.update(classification_metrics(targets_all, probs_all))
            val_metrics = evaluate(classifier, val_loader, class_weights=class_weights)

            improved = val_metrics["loss"] < (best_val_loss - args.early_stop_min_delta)
            if improved:
                best_val_loss = val_metrics["loss"]
                best_epoch = epoch
                epochs_without_improvement = 0
                torch.save(
                    {
                        "classifier_state_dict": classifier.state_dict(),
                        "epoch": epoch,
                        "val_loss": best_val_loss,
                        "class_weighting": args.class_weighting,
                        "class_weights": None if class_weights is None else class_weights.clone(),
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
                "classifier_state_dict": classifier.state_dict(),
                "epoch": completed_epochs,
                "stopped_early": stopped_early,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "class_weighting": args.class_weighting,
                "class_weights": None if class_weights is None else class_weights.clone(),
            },
            last_model_path,
        )

        if best_model_path.exists():
            best_payload = torch.load(best_model_path, map_location="cpu")
            classifier.load_state_dict(best_payload["classifier_state_dict"])

        test_metrics = evaluate(classifier, test_loader, class_weights=class_weights)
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
    if args.mode == "precompute":
        precompute_embeddings(args)
        return
    train_classifier(args, runtime_config)


if __name__ == "__main__":
    main()
