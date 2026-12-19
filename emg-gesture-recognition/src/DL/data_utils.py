from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


_SPLITS = ("train", "val", "test")


def _load_split(data_dir: Path, split: str, n_channels: int, window_size: int):
    x_path = data_dir / f"X_{split}.npy"
    y_path = data_dir / f"y_{split}.npy"
    missing = [str(path) for path in (x_path, y_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {split} split file(s): {', '.join(missing)}. "
            "Run src/preprocess_pipiline.py to generate the window splits."
        )

    X = np.load(x_path, allow_pickle=False)
    y = np.load(y_path, allow_pickle=False)
    if X.ndim != 3 or X.shape[1:] != (n_channels, window_size):
        raise ValueError(
            f"Expected {x_path} to have shape (N, {n_channels}, {window_size}), "
            f"got {X.shape}."
        )
    if y.ndim != 1 or len(X) != len(y):
        raise ValueError(
            f"Expected {y_path} to contain one label per window; "
            f"got X shape {X.shape} and y shape {y.shape}."
        )

    # Ensure writable, contiguous arrays with model-compatible dtypes before
    # wrapping them without a copy in PyTorch tensors.
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.ascontiguousarray(y, dtype=np.int64)
    return TensorDataset(torch.from_numpy(X), torch.from_numpy(y))


def build_dataloaders(cfg: dict) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Load the preprocessed train, validation, and test window splits."""
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    # Relative data paths are based on the working directory. Run training
    # from emg-gesture-recognition/ so data/windows resolves as configured.
    data_dir = Path(data_cfg["data_dir"])
    n_channels = int(data_cfg["n_channels"])
    window_size = int(data_cfg["window_size"])
    batch_size = int(train_cfg["batch_size"])
    num_workers = int(data_cfg.get("num_workers", 0))
    if batch_size < 1:
        raise ValueError("training.batch_size must be greater than zero.")
    if num_workers < 0:
        raise ValueError("data.num_workers cannot be negative.")

    datasets = {
        split: _load_split(data_dir, split, n_channels, window_size)
        for split in _SPLITS
    }
    loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
    }
    return tuple(
        DataLoader(datasets[split], shuffle=(split == "train"), **loader_options)
        for split in _SPLITS
    )
