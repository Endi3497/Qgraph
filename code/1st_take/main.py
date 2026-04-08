import argparse
import json
import os
from datetime import datetime
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Sequence, TextIO

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import DataConfig, ModelConfig, TrainConfig
from data_loader import SlideGraphDataset, collate_slide_samples
from model import HierarchicalQuantumWSIModel


def optional_int(value: str):
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in {"none", "null", "all"}:
        return None
    return int(value)


def parse_args():
    parser = argparse.ArgumentParser(description="Trainable PennyLane + Torch hierarchical WSI model")
    parser.add_argument("--mode", default="train", choices=["train", "inspect"])
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--max-train-slides", type=optional_int, default=None)
    parser.add_argument("--max-val-slides", type=optional_int, default=None)
    parser.add_argument("--max-cells-per-patch", type=optional_int, default=24)
    parser.add_argument("--max-patches-per-slide", type=optional_int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--recon-weight", type=float, default=0.1)
    parser.add_argument("--early-stop-patience", type=optional_int, default=None)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0)
    parser.add_argument("--local-layers", type=int, default=2)
    parser.add_argument("--global-layers", type=int, default=2)
    parser.add_argument("--decoder-layers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--log-dir", default="/home/jy6923/Qgraph/results/first_take/internal/logs")
    parser.add_argument("--model-dir", default="/home/jy6923/Qgraph/results/first_take/internal/model")
    parser.add_argument("--inspect-split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--inspect-slides", type=int, default=1)
    return parser.parse_args()


def build_configs(args):
    data_config = DataConfig(
        max_cells_per_patch=args.max_cells_per_patch,
        max_patches_per_slide=args.max_patches_per_slide,
    )
    model_config = ModelConfig(
        local_layers=args.local_layers,
        global_layers=args.global_layers,
        decoder_layers=args.decoder_layers,
        seed=args.seed,
    )
    train_config = TrainConfig(
        train_split=args.train_split,
        val_split=args.val_split,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        recon_weight=args.recon_weight,
        early_stop_patience=args.early_stop_patience,
        early_stop_min_delta=args.early_stop_min_delta,
        log_every=args.log_every,
        log_dir=args.log_dir,
        model_dir=args.model_dir,
    )
    return data_config, model_config, train_config


def seed_everything(seed: int):
    torch.manual_seed(seed)


def make_loader(dataset: SlideGraphDataset, batch_size: int, shuffle: bool) -> DataLoader:
    # Each slide expands into a large dynamic graph, so we stream one slide at a time.
    # `batch_size` is treated as gradient-accumulation steps in training, not a loader batch.
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=shuffle,
        collate_fn=collate_slide_samples,
    )


def slide_forward(model: HierarchicalQuantumWSIModel, slide_sample, recon_weight: float) -> Dict[str, torch.Tensor]:
    output = model(slide_sample, return_traces=False)
    logits = output["logits"].unsqueeze(0)
    targets = torch.tensor([slide_sample.label], dtype=torch.long, device=model.device)
    classification_loss = F.cross_entropy(logits, targets)
    reconstruction_loss = output["reconstruction_loss"]
    loss = classification_loss + recon_weight * reconstruction_loss
    probabilities = torch.softmax(logits, dim=-1)
    positive_probs = probabilities[:, 1]
    predictions = (positive_probs >= 0.5).long()
    return {
        "loss": loss,
        "classification_loss": classification_loss,
        "reconstruction_loss": reconstruction_loss,
        "logits": logits,
        "targets": targets,
        "probabilities": probabilities,
        "positive_probs": positive_probs,
        "predictions": predictions,
    }


def emit_log(log_handle: TextIO, payload: Dict):
    line = json.dumps(payload)
    print(line)
    log_handle.write(line + "\n")
    log_handle.flush()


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
    auroc = binary_auroc(targets, positive_probs)
    auprc = binary_auprc(targets, positive_probs)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auroc": auroc,
        "auprc": auprc,
    }


def epoch_metrics(mean_loss: float, targets: Sequence[int], positive_probs: Sequence[float]) -> Dict[str, float]:
    metrics = {"loss": mean_loss}
    metrics.update(classification_metrics(targets, positive_probs))
    return metrics


def evaluate(model: HierarchicalQuantumWSIModel, loader: DataLoader, recon_weight: float) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_classification_loss = 0.0
    total_reconstruction_loss = 0.0
    total_batches = 0
    targets_all: List[int] = []
    positive_probs_all: List[float] = []

    with torch.no_grad():
        for slides in loader:
            slide_sample = slides[0]
            metrics = slide_forward(model, slide_sample, recon_weight=recon_weight)
            total_loss += float(metrics["loss"].item())
            total_classification_loss += float(metrics["classification_loss"].item())
            total_reconstruction_loss += float(metrics["reconstruction_loss"].item())
            total_batches += 1
            targets_all.extend(int(value) for value in metrics["targets"].detach().cpu().tolist())
            positive_probs_all.extend(float(value) for value in metrics["positive_probs"].detach().cpu().tolist())

    if total_batches == 0:
        metrics = epoch_metrics(0.0, [], [])
        metrics["classification_loss"] = 0.0
        metrics["reconstruction_loss"] = 0.0
        return metrics

    metrics = epoch_metrics(total_loss / total_batches, targets_all, positive_probs_all)
    metrics["classification_loss"] = total_classification_loss / total_batches
    metrics["reconstruction_loss"] = total_reconstruction_loss / total_batches
    return metrics


def save_checkpoint(path: Path, model: HierarchicalQuantumWSIModel, model_config: ModelConfig, train_config: TrainConfig, epoch: int, val_loss: float):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model_config.__dict__,
            "train_config": train_config.__dict__,
            "epoch": epoch,
            "val_loss": val_loss,
        },
        path,
    )


def train(
    model: HierarchicalQuantumWSIModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    model_config: ModelConfig,
    train_config: TrainConfig,
):
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )

    best_val_loss = float("inf")
    no_improve_epochs = 0
    stopped_early = False
    interrupted = False
    final_epoch = 0
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(train_config.log_dir)
    model_dir = Path(train_config.model_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"train_{timestamp}.jsonl"
    best_model_path = model_dir / f"model_{timestamp}_best.pt"
    last_model_path = model_dir / f"model_{timestamp}_last.pt"

    with open(log_path, "w", encoding="utf-8") as log_handle:
        emit_log(
            log_handle,
            {
                "event": "run_started",
                "timestamp": timestamp,
                "log_path": str(log_path),
                "best_model_path": str(best_model_path),
                "last_model_path": str(last_model_path),
                "train_size": len(train_loader.dataset),
                "val_size": len(val_loader.dataset),
                "loader_batch_size": 1,
                "effective_batch_size": train_config.batch_size,
                "model_config": model_config.__dict__,
                "train_config": train_config.__dict__,
            },
        )
        try:
            for epoch in range(1, train_config.epochs + 1):
                final_epoch = epoch
                model.train()
                running_loss = 0.0
                running_classification_loss = 0.0
                running_reconstruction_loss = 0.0
                step_count = 0
                train_targets: List[int] = []
                train_positive_probs: List[float] = []
                optimizer.zero_grad(set_to_none=True)

                accumulation_steps = max(train_config.batch_size, 1)
                total_train_steps = len(train_loader)

                for step, slides in enumerate(train_loader, start=1):
                    slide_sample = slides[0]
                    metrics = slide_forward(model, slide_sample, recon_weight=train_config.recon_weight)
                    (metrics["loss"] / accumulation_steps).backward()

                    should_step = (step % accumulation_steps == 0) or (step == total_train_steps)
                    if should_step:
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

                    running_loss += float(metrics["loss"].item())
                    running_classification_loss += float(metrics["classification_loss"].item())
                    running_reconstruction_loss += float(metrics["reconstruction_loss"].item())
                    step_count += 1
                    train_targets.extend(int(value) for value in metrics["targets"].detach().cpu().tolist())
                    train_positive_probs.extend(float(value) for value in metrics["positive_probs"].detach().cpu().tolist())

                    if step % train_config.log_every == 0:
                        emit_log(
                            log_handle,
                            {
                                "event": "train_step",
                                "timestamp": timestamp,
                                "epoch": epoch,
                                "step": step,
                                "optimizer_step": (step - 1) // accumulation_steps + 1,
                                "train_loss": running_loss / step_count,
                                "train_classification_loss": running_classification_loss / step_count,
                                "train_reconstruction_loss": running_reconstruction_loss / step_count,
                            },
                        )

                train_metrics = epoch_metrics(
                    running_loss / max(step_count, 1),
                    train_targets,
                    train_positive_probs,
                )
                train_metrics["classification_loss"] = running_classification_loss / max(step_count, 1)
                train_metrics["reconstruction_loss"] = running_reconstruction_loss / max(step_count, 1)
                val_metrics = evaluate(model, val_loader, recon_weight=train_config.recon_weight)

                summary = {
                    "event": "epoch_end",
                    "timestamp": timestamp,
                    "epoch": epoch,
                    "train_loss": train_metrics["loss"],
                    "train_classification_loss": train_metrics["classification_loss"],
                    "train_reconstruction_loss": train_metrics["reconstruction_loss"],
                    "train_accuracy": train_metrics["accuracy"],
                    "train_auroc": train_metrics["auroc"],
                    "train_precision": train_metrics["precision"],
                    "train_recall": train_metrics["recall"],
                    "train_f1": train_metrics["f1"],
                    "train_auprc": train_metrics["auprc"],
                    "val_loss": val_metrics["loss"],
                    "val_classification_loss": val_metrics["classification_loss"],
                    "val_reconstruction_loss": val_metrics["reconstruction_loss"],
                    "val_accuracy": val_metrics["accuracy"],
                    "val_auroc": val_metrics["auroc"],
                    "val_precision": val_metrics["precision"],
                    "val_recall": val_metrics["recall"],
                    "val_f1": val_metrics["f1"],
                    "val_auprc": val_metrics["auprc"],
                }
                emit_log(log_handle, summary)

                if val_metrics["loss"] < (best_val_loss - train_config.early_stop_min_delta):
                    best_val_loss = val_metrics["loss"]
                    no_improve_epochs = 0
                    save_checkpoint(best_model_path, model, model_config, train_config, epoch, best_val_loss)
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
                    no_improve_epochs += 1
                    emit_log(
                        log_handle,
                        {
                            "event": "early_stop_counter",
                            "timestamp": timestamp,
                            "epoch": epoch,
                            "no_improve_epochs": no_improve_epochs,
                            "patience": train_config.early_stop_patience,
                            "best_val_loss": best_val_loss,
                            "current_val_loss": val_metrics["loss"],
                        },
                    )

                    if train_config.early_stop_patience is not None and no_improve_epochs >= train_config.early_stop_patience:
                        stopped_early = True
                        emit_log(
                            log_handle,
                            {
                                "event": "early_stop_triggered",
                                "timestamp": timestamp,
                                "epoch": epoch,
                                "best_val_loss": best_val_loss,
                                "current_val_loss": val_metrics["loss"],
                                "patience": train_config.early_stop_patience,
                                "min_delta": train_config.early_stop_min_delta,
                            },
                        )
                        break
        except KeyboardInterrupt:
            stopped_early = True
            interrupted = True
            interrupt_path = model_dir / f"model_{timestamp}_interrupt.pt"
            save_checkpoint(interrupt_path, model, model_config, train_config, final_epoch, best_val_loss)
            emit_log(
                log_handle,
                {
                    "event": "interrupted",
                    "timestamp": timestamp,
                    "epoch": final_epoch,
                    "path": str(interrupt_path),
                },
            )

        if not interrupted:
            final_val_metrics = evaluate(model, val_loader, recon_weight=train_config.recon_weight)
            save_checkpoint(last_model_path, model, model_config, train_config, final_epoch, final_val_metrics["loss"])
            emit_log(
                log_handle,
                {
                    "event": "last_model_saved",
                    "timestamp": timestamp,
                    "epoch": final_epoch,
                    "val_loss": final_val_metrics["loss"],
                    "path": str(last_model_path),
                },
            )
        emit_log(
            log_handle,
            {
                "event": "run_finished",
                "timestamp": timestamp,
                "best_model_path": str(best_model_path),
                "last_model_path": str(last_model_path),
                "log_path": str(log_path),
                "stopped_early": stopped_early,
                "interrupted": interrupted,
                "final_epoch": final_epoch,
            },
        )


def inspect(model: HierarchicalQuantumWSIModel, loader: DataLoader, max_slides: int):
    model.eval()
    inspected = 0
    with torch.no_grad():
        for slides in loader:
            for slide_sample in slides:
                output = model(slide_sample, return_traces=True)
                summary = {
                    "slide_id": output["slide_id"],
                    "label": output["label"],
                    "feature_dim": int(output["feature"].shape[0]),
                    "probabilities": [float(value) for value in output["probabilities"].tolist()],
                    "reconstruction_loss": float(output["reconstruction_loss"].item()),
                    "patch_count": len(slide_sample.patches),
                    "patch_traces": [
                        {
                            "patch_name": patch_trace["patch_name"],
                            "levels": [asdict(level) for level in patch_trace["levels"]],
                        }
                        for patch_trace in output.get("patch_traces", [])
                    ],
                    "slide_traces": [asdict(level) for level in output.get("slide_traces", [])],
                }
                print(json.dumps(summary, indent=2))
                inspected += 1
                if inspected >= max_slides:
                    return


def main():
    args = parse_args()
    seed_everything(args.seed)
    data_config, model_config, train_config = build_configs(args)
    model = HierarchicalQuantumWSIModel(model_config)

    if args.mode == "inspect":
        inspect_dataset = SlideGraphDataset(
            data_config=data_config,
            split=args.inspect_split,
            max_slides=args.inspect_slides,
        )
        inspect_loader = make_loader(inspect_dataset, batch_size=1, shuffle=False)
        inspect(model, inspect_loader, max_slides=args.inspect_slides)
        return

    train_dataset = SlideGraphDataset(
        data_config=data_config,
        split=train_config.train_split,
        max_slides=args.max_train_slides,
    )
    val_dataset = SlideGraphDataset(
        data_config=data_config,
        split=train_config.val_split,
        max_slides=args.max_val_slides,
    )

    train_loader = make_loader(train_dataset, batch_size=train_config.batch_size, shuffle=True)
    val_loader = make_loader(val_dataset, batch_size=train_config.batch_size, shuffle=False)
    train(model, train_loader, val_loader, model_config, train_config)


if __name__ == "__main__":
    main()
