from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


_SPLITS = ("train", "val", "test")


class EMGWindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, augment: bool = False):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        x = self.X[idx].clone()  # [C, T] = [6, 400]
        if self.augment:
            # 1. Per-channel amplitude scaling (simulates contraction force & electrode impedance shifts)
            scale = torch.empty((x.size(0), 1)).uniform_(0.75, 1.25)
            x = x * scale

            # 2. Additive Gaussian noise (prevents memorizing exact training repetitions)
            if torch.rand(1).item() < 0.8:
                noise_std = torch.empty(1).uniform_(0.02, 0.08).item()
                x = x + torch.randn_like(x) * noise_std

            # 3. Random time shift (±25 samples = ±12.5 ms at 2000 Hz)
            shift = torch.randint(-25, 26, (1,)).item()
            if shift != 0:
                x = torch.roll(x, shifts=shift, dims=-1)

        return x, self.y[idx]


def _load_split(
    data_dir: Path,
    split: str,
    arch: str,
    n_channels: int,
    window_size: int,
    n_features: int,
) -> EMGWindowDataset:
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
    if arch == "MLP":
        expected_shape = (n_features,)
        valid_shape = X.ndim == 2 and X.shape[1:] == expected_shape
        expected_description = f"(N, {n_features})"
    else:
        expected_shape = (n_channels, window_size)
        valid_shape = X.ndim == 3 and X.shape[1:] == expected_shape
        expected_description = f"(N, {n_channels}, {window_size})"
    if not valid_shape:
        raise ValueError(f"Expected {x_path} to have shape {expected_description}, got {X.shape}.")
    if y.ndim != 1 or len(X) != len(y):
        raise ValueError(
            f"Expected {y_path} to contain one label per window; "
            f"got X shape {X.shape} and y shape {y.shape}."
        )

    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.ascontiguousarray(y, dtype=np.int64)
    return EMGWindowDataset(X, y, augment=(split == "train" and arch != "MLP"))


def build_dataloaders(
    cfg: dict, held_out_subject: int | None = None
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Load window splits, optionally filtering to one leave-subject-out fold."""
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    arch = cfg["model"]["arch"]
    data_dir = Path(data_cfg["data_dir"])
    n_channels = int(data_cfg["n_channels"])
    window_size = int(data_cfg.get("window_size", 0))
    n_features = int(data_cfg.get("n_features", 0))
    batch_size = int(train_cfg["batch_size"])
    num_workers = int(data_cfg.get("num_workers", 0))

    if batch_size < 1:
        raise ValueError("training.batch_size must be greater than zero.")
    if num_workers < 0:
        raise ValueError("data.num_workers cannot be negative.")

    datasets = {
        split: _load_split(data_dir, split, arch, n_channels, window_size, n_features)
        for split in _SPLITS
    }
    if held_out_subject is not None:
        for split in _SPLITS:
            subject_path = data_dir / f"subject_{split}.npy"
            if not subject_path.is_file():
                raise FileNotFoundError(
                    f"Missing {subject_path}; rerun src.preprocess_pipiline to save subject IDs."
                )
            subjects = np.load(subject_path, allow_pickle=False)
            if subjects.ndim != 1 or len(subjects) != len(datasets[split]):
                raise ValueError(
                    f"Expected one subject ID per {split} window in {subject_path}; "
                    f"got {subjects.shape} for {len(datasets[split])} windows."
                )
            keep = subjects == held_out_subject if split == "test" else subjects != held_out_subject
            if not np.any(keep):
                raise ValueError(
                    f"LOSO subject {held_out_subject} leaves the {split} split empty."
                )
            datasets[split].X = datasets[split].X[keep]
            datasets[split].y = datasets[split].y[keep]
    if arch == "MLP" and data_cfg.get("scale_features", False):
        train_x = datasets["train"].X
        mean = train_x.mean(dim=0, keepdim=True)
        std = train_x.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-8)
        for dataset in datasets.values():
            dataset.X = (dataset.X - mean) / std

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
