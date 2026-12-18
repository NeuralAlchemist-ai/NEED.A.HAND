import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.io import loadmat


# ============================================================
# 1. DEFAULT PATHS & CONFIGURATION
# ============================================================

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent
DEFAULT_CONFIG_PATH = SRC_DIR / "configs" / "data.yaml"

FS = 2000
CHANNELS = [0, 1, 3, 4, 5, 7]
WINDOW_MS = 200
STRIDE_MS = 50
WINDOW_SIZE = int(FS * WINDOW_MS / 1000)
STRIDE = int(FS * STRIDE_MS / 1000)
MIN_LABEL_PURITY = 1.0
TRAIN_REPETITIONS = [0, 1, 2, 3, 4]
VAL_REPETITIONS = [5]
TEST_REPETITIONS = [6]
NUM_CLASSES = 18
ALL_CLASSES = np.arange(NUM_CLASSES)
FEATURE_THRESHOLD = 0.1
FEATURE_NAMES = ["MAV", "RMS", "WL", "ZC", "SSC"]


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve relative paths against the emg-gesture-recognition root."""
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_DIR / path


def load_data_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """Load data and preprocessing configuration from YAML."""
    resolved = Path(config_path)
    if not resolved.is_absolute() and not resolved.exists():
        resolved = SRC_DIR / config_path
    if not resolved.exists():
        resolved = PROJECT_DIR / config_path

    with open(resolved, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ============================================================
# 2. LOAD DATA
# ============================================================


def load_recording(mat_path: str | Path, fs: int = FS, num_classes: int = NUM_CLASSES):
    """
    Load one NinaPro DB2 recording.

    Inputs:
        emg          - raw/preprocessed EMG signal
        restimulus   - refined gesture labels
        rerepetition - refined repetition annotations

    Returns:
        emg, labels, repetitions
    """
    all_classes = np.arange(num_classes)
    mat = loadmat(mat_path)

    emg = np.asarray(mat["emg"], dtype=np.float32)
    labels = np.asarray(mat["restimulus"]).squeeze().astype(np.int64)
    repetitions = np.asarray(mat["rerepetition"]).squeeze().astype(np.int64)

    if emg.ndim != 2:
        raise ValueError(f"Expected 2D EMG array, got {emg.shape}")

    if labels.ndim != 1 or repetitions.ndim != 1:
        raise ValueError("Labels and repetitions must be one-dimensional.")

    if len(emg) != len(labels) or len(emg) != len(repetitions):
        raise ValueError("EMG, labels and repetitions have different lengths.")

    if not np.isfinite(emg).all():
        raise ValueError("EMG contains NaN or infinite values.")

    if not np.isin(labels, all_classes).all():
        raise ValueError("Unexpected gesture labels found.")

    print("\n========== RECORDING ==========")
    print("Source file:", mat_path)
    print("EMG shape:", emg.shape)
    print("Number of samples:", len(emg))
    print("Recording duration:", round(len(emg) / fs, 2), "seconds")
    print("Available channels:", emg.shape[1])
    print("Gesture labels:", np.unique(labels))
    print("Repetitions:", np.unique(repetitions))

    return emg, labels, repetitions


# ============================================================
# 3. SELECT EMG CHANNELS
# ============================================================


def select_channels(emg: np.ndarray, channels: list[int] = CHANNELS):
    """
    Select provisional forearm channels.
    """
    if max(channels) >= emg.shape[1]:
        raise ValueError("Selected channel index exceeds available channels.")

    selected = emg[:, channels]

    print("\n========== CHANNEL SELECTION ==========")
    print("Selected zero-based channels:", channels)
    print("Selected one-based channels:", [c + 1 for c in channels])
    print("Selected EMG shape:", selected.shape)

    return selected


# ============================================================
# 4. TRAINING-ONLY NORMALIZATION
# ============================================================


def normalize_emg(
    emg: np.ndarray,
    repetitions: np.ndarray,
    train_repetitions: list[int] = TRAIN_REPETITIONS,
):
    """
    Fit normalization statistics using training repetitions only.

    The test and validation recordings must not influence
    the normalization statistics.
    """
    train_samples = np.isin(repetitions, train_repetitions)

    if not np.any(train_samples):
        raise ValueError("No training samples found.")

    train_emg = emg[train_samples]

    mean = train_emg.mean(axis=0)
    std = train_emg.std(axis=0)

    # Prevent division by zero for constant channels.
    std = np.where(std < 1e-8, 1.0, std)

    normalized = (emg - mean) / std

    print("\n========== NORMALIZATION ==========")
    print("Training samples used:", len(train_emg))
    print("Channel means:", mean)
    print("Channel standard deviations:", std)

    return normalized, mean, std


# ============================================================
# 5. WINDOWING
# ============================================================


def create_windows(
    emg: np.ndarray,
    labels: np.ndarray,
    repetitions: np.ndarray,
    fs: int = FS,
    window_ms: int = WINDOW_MS,
    stride_ms: int = STRIDE_MS,
    min_label_purity: float = MIN_LABEL_PURITY,
):
    """
    Create sliding windows.

    Window:
        200 ms = 400 samples (at 2000 Hz)

    Stride:
        50 ms = 100 samples (at 2000 Hz)

    A window is accepted only when:
        - Label purity meets min_label_purity.
        - Every sample belongs to the same repetition.

    Returns:
        X       - [number_of_windows, channels, window_size]
        y       - gesture labels
        reps    - repetition IDs
        starts  - original starting sample indices
    """
    window_size = int(fs * window_ms / 1000)
    stride = int(fs * stride_ms / 1000)

    windows = []
    window_labels = []
    window_repetitions = []
    starts = []

    for start in range(0, len(emg) - window_size + 1, stride):
        end = start + window_size

        signal_window = emg[start:end]
        label_window = labels[start:end]
        repetition_window = repetitions[start:end]

        # Do not allow windows to cross repetition boundaries.
        if not np.all(repetition_window == repetition_window[0]):
            continue

        if min_label_purity >= 1.0:
            if not np.all(label_window == label_window[0]):
                continue
            window_label = label_window[0]
        else:
            unique_labels, counts = np.unique(label_window, return_counts=True)
            best_idx = int(np.argmax(counts))
            if counts[best_idx] / len(label_window) < min_label_purity:
                continue
            window_label = unique_labels[best_idx]

        windows.append(signal_window.T)
        window_labels.append(window_label)
        window_repetitions.append(repetition_window[0])
        starts.append(start)

    if len(windows) == 0:
        raise ValueError("No valid windows were generated.")

    X = np.asarray(windows, dtype=np.float32)
    y = np.asarray(window_labels, dtype=np.int64)
    reps = np.asarray(window_repetitions, dtype=np.int64)
    starts = np.asarray(starts, dtype=np.int64)

    print("\n========== WINDOWING ==========")
    print("Window size:", window_size, "samples")
    print("Window duration:", window_ms, "ms")
    print("Stride:", stride, "samples")
    print("Stride duration:", stride_ms, "ms")
    print("Window tensor shape:", X.shape)

    return X, y, reps, starts


# ============================================================
# 6. EXTRACT EMG FEATURES
# ============================================================


def extract_features(X: np.ndarray, feature_threshold: float = FEATURE_THRESHOLD):
    """
    Extract five features from each channel:

        MAV - Mean Absolute Value
        RMS - Root Mean Square
        WL  - Waveform Length
        ZC  - Zero Crossings
        SSC - Slope Sign Changes

    Input:
        X: [N, channels, samples]

    Output:
        features: [N, channels * 5]
    """
    # Mean Absolute Value
    mav = np.mean(np.abs(X), axis=2)

    # Root Mean Square
    rms = np.sqrt(np.mean(X ** 2, axis=2))

    # Waveform Length
    differences = np.diff(X, axis=2)
    wl = np.sum(np.abs(differences), axis=2)

    # Zero Crossings
    left = X[:, :, :-1]
    right = X[:, :, 1:]

    zc = np.sum(
        (left * right < 0) & (np.abs(right - left) >= feature_threshold),
        axis=2,
    )

    # Slope Sign Changes
    previous = X[:, :, 1:-1] - X[:, :, :-2]
    following = X[:, :, 1:-1] - X[:, :, 2:]

    ssc = np.sum(
        (previous * following > 0)
        & (np.abs(previous) >= feature_threshold)
        & (np.abs(following) >= feature_threshold),
        axis=2,
    )

    # [N, channels, 5]
    features = np.stack([mav, rms, wl, zc, ssc], axis=2)

    # [N, channels * 5]
    features = features.reshape(len(X), -1)

    return features.astype(np.float32)


# ============================================================
# 7. SPLIT DATA BY REPETITION
# ============================================================


def split_data(
    X: np.ndarray,
    y: np.ndarray,
    repetitions: np.ndarray,
    train_repetitions: list[int] = TRAIN_REPETITIONS,
    val_repetitions: list[int] = VAL_REPETITIONS,
    test_repetitions: list[int] = TEST_REPETITIONS,
):
    """
    Train: repetitions 0, 1, 2, 3, 4
    Val:   repetition 5
    Test:  repetition 6

    The same repetition ID is assigned to exactly one split.
    """
    train_mask = np.isin(repetitions, train_repetitions)
    val_mask = np.isin(repetitions, val_repetitions)
    test_mask = np.isin(repetitions, test_repetitions)

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
        raise ValueError("One of the data splits is empty.")

    print("\n========== DATA SPLIT ==========")
    print("Training windows:", len(X_train))
    print("Validation windows:", len(X_val))
    print("Test windows:", len(X_test))

    return X_train, y_train, X_val, y_val, X_test, y_test


# ============================================================
# 8. CHECK CLASS DISTRIBUTIONS
# ============================================================


def print_distribution(name: str, labels: np.ndarray, num_classes: int = NUM_CLASSES):
    """
    Print the number of windows for each gesture and return class counts.
    """
    all_classes = np.arange(num_classes)
    counts = np.bincount(labels, minlength=num_classes)

    print(f"\n{name} class distribution:")

    distribution = {}
    for class_id, count in enumerate(counts):
        gesture_name = "Rest" if class_id == 0 else f"Gesture {class_id}"
        print(f"{gesture_name:12s}: {count}")
        distribution[str(class_id)] = int(count)

    missing = all_classes[counts == 0]

    if len(missing) > 0:
        raise ValueError(
            f"{name} is missing classes: {missing.tolist()}. "
            "Check the repetition annotations and windowing."
        )

    return distribution


# ============================================================
# 9. SAVE & LOAD PREPROCESSED DATA
# ============================================================


def save_processed_data(
    output_dir: Path,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    cfg: dict,
    distributions: dict,
    windows_splits: tuple | None = None,
) -> Path:
    """Persist processed splits and metadata for downstream model training."""
    output_dir.mkdir(parents=True, exist_ok=True)

    features_path = output_dir / "features.npz"
    np.savez_compressed(
        features_path,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        mean=mean,
        std=std,
        channels=np.asarray(cfg["preprocessing"]["channels"], dtype=np.int64),
        feature_names=np.asarray(cfg["preprocessing"]["feature_names"]),
    )

    if windows_splits is not None:
        Xw_train, yw_train, Xw_val, yw_val, Xw_test, yw_test = windows_splits
        np.savez_compressed(
            output_dir / "windows.npz",
            X_train=Xw_train,
            y_train=yw_train,
            X_val=Xw_val,
            y_val=yw_val,
            X_test=Xw_test,
            y_test=yw_test,
        )

    metadata = {
        "dataset": cfg["dataset"],
        "preprocessing": cfg["preprocessing"],
        "split": cfg["split"],
        "shapes": {
            "X_train": list(X_train.shape),
            "y_train": list(y_train.shape),
            "X_val": list(X_val.shape),
            "y_val": list(y_val.shape),
            "X_test": list(X_test.shape),
            "y_test": list(y_test.shape),
        },
        "normalization": {
            "mean": [float(x) for x in mean],
            "std": [float(x) for x in std],
        },
        "class_distributions": distributions,
    }

    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\n========== SAVED PROCESSED DATA ==========")
    print("Features saved to:", features_path)
    if windows_splits is not None:
        print("Windows saved to:", output_dir / "windows.npz")
    print("Metadata saved to:", metadata_path)

    return features_path


def load_processed_data(processed_dir: str | Path) -> tuple:
    """Load preprocessed feature splits and metadata from processed_dir."""
    resolved_dir = resolve_project_path(processed_dir)
    features_path = resolved_dir / "features.npz"
    metadata_path = resolved_dir / "metadata.json"

    if not features_path.exists():
        raise FileNotFoundError(
            f"Processed data not found at {features_path}. "
            "Run src/preprocess_pipiline.py first."
        )

    data = np.load(features_path, allow_pickle=False)
    metadata = {}
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    return (
        data["X_train"],
        data["y_train"],
        data["X_val"],
        data["y_val"],
        data["X_test"],
        data["y_test"],
        metadata,
    )


def run_preprocessing(config_path: str | Path = DEFAULT_CONFIG_PATH) -> Path:
    """Execute the full preprocessing pipeline defined in a YAML data config."""
    cfg = load_data_config(config_path)
    dataset_cfg = cfg["dataset"]
    prep_cfg = cfg["preprocessing"]
    split_cfg = cfg["split"]

    mat_path = resolve_project_path(dataset_cfg["raw_mat_path"])
    output_dir = resolve_project_path(dataset_cfg["processed_dir"])
    fs = int(dataset_cfg["fs"])
    num_classes = int(dataset_cfg["num_classes"])

    emg, labels, repetitions = load_recording(mat_path, fs=fs, num_classes=num_classes)
    emg_selected = select_channels(emg, channels=prep_cfg["channels"])
    emg_norm, mean, std = normalize_emg(
        emg_selected,
        repetitions,
        train_repetitions=split_cfg["train_repetitions"],
    )
    X_windows, y_windows, window_reps, _ = create_windows(
        emg_norm,
        labels,
        repetitions,
        fs=fs,
        window_ms=int(prep_cfg["window_ms"]),
        stride_ms=int(prep_cfg["stride_ms"]),
        min_label_purity=float(prep_cfg["min_label_purity"]),
    )

    features = extract_features(
        X_windows,
        feature_threshold=float(prep_cfg["feature_threshold"]),
    )

    X_train, y_train, X_val, y_val, X_test, y_test = split_data(
        features,
        y_windows,
        window_reps,
        train_repetitions=split_cfg["train_repetitions"],
        val_repetitions=split_cfg["val_repetitions"],
        test_repetitions=split_cfg["test_repetitions"],
    )

    distributions = {
        "train": print_distribution("Train", y_train, num_classes=num_classes),
        "val": print_distribution("Val", y_val, num_classes=num_classes),
        "test": print_distribution("Test", y_test, num_classes=num_classes),
    }

    windows_splits = None
    if prep_cfg.get("save_windows", False):
        windows_splits = split_data(
            X_windows,
            y_windows,
            window_reps,
            train_repetitions=split_cfg["train_repetitions"],
            val_repetitions=split_cfg["val_repetitions"],
            test_repetitions=split_cfg["test_repetitions"],
        )

    return save_processed_data(
        output_dir=output_dir,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        mean=mean,
        std=std,
        cfg=cfg,
        distributions=distributions,
        windows_splits=windows_splits,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess NinaPro DB2 EMG data and save feature splits."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to the data YAML config file.",
    )
    args = parser.parse_args()
    run_preprocessing(args.config)


if __name__ == "__main__":
    main()
