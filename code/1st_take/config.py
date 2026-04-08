from dataclasses import dataclass
from typing import Optional, Tuple


MODEL_FEATURE_COLUMNS: Tuple[str, ...] = (
    "cell_type",
    "area",
    "aspect",
    "CV",
    "entropy",
    "clump_count",
    "clump_density",
    "clump_dominance",
)


@dataclass(frozen=True)
class DataConfig:
    split_csv: str = "/home/jy6923/Qgraph/label/breast/internal/taskG/Profiled ER/Profiled ER_split_5fold_fold0.csv"
    normalized_root: str = "/home/jy6923/Qgraph/data/breast/internal/preprocessed/16patch"
    feature_columns: Tuple[str, ...] = MODEL_FEATURE_COLUMNS
    max_cells_per_patch: Optional[int] = None
    max_patches_per_slide: Optional[int] = None


@dataclass(frozen=True)
class ModelConfig:
    feature_dim: int = 8
    qubits_per_node: int = 8
    total_qubits: int = 16
    local_layers: int = 2
    global_layers: int = 2
    decoder_layers: int = 2
    num_classes: int = 2
    seed: int = 7
    backend: str = "lightning.qubit"


@dataclass(frozen=True)
class TrainConfig:
    train_split: str = "train"
    val_split: str = "val"
    epochs: int = 5
    batch_size: int = 1
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    recon_weight: float = 0.1
    early_stop_patience: Optional[int] = None
    early_stop_min_delta: float = 0.0
    log_every: int = 10
    log_dir: str = "/home/jy6923/Qgraph/results/first_take/internal/logs"
    model_dir: str = "/home/jy6923/Qgraph/results/first_take/internal/model"
