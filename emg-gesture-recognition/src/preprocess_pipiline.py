import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from numpy.lib.stride_tricks import sliding_window_view
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt


DEFAULT_CONFIG_PATH = Path("src/configs/data.yaml")


def load_data_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """Load data and preprocessing configuration from YAML."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def discover_recordings(
    raw_dir: Path,
    subject_glob: str,
    exercises: list[str],
) -> list[tuple[str, str, Path]]:
    """Discover NinaPro DB2 subject recordings sorted numerically by subject ID."""
    subject_dirs = [p for p in raw_dir.glob(subject_glob) if p.is_dir()]
    subject_dirs.sort(key=lambda p: int(p.name.split("s")[-1]))

    recordings = []
    for subj_dir in subject_dirs:
        subj_id = subj_dir.name.split("s")[-1]
        for ex in exercises:
            mat_path = subj_dir / f"S{subj_id}_{ex}_A1.mat"
            if mat_path.exists():
                recordings.append((subj_dir.name, ex, mat_path))

    if not recordings:
        raise FileNotFoundError(
            f"No recordings found in {raw_dir} matching {subject_glob} for {exercises}."
        )
    return recordings


# ============================================================
# 2. LOAD & NORMALIZE RECORDING
# ============================================================


def load_recording(mat_path: str | Path):
    """Load EMG signal, stimulus labels, and repetition IDs from one .mat file."""
    mat = loadmat(mat_path, variable_names=["emg", "restimulus", "rerepetition"])

    emg = np.asarray(mat["emg"], dtype=np.float32)
    labels = np.asarray(mat["restimulus"]).squeeze().astype(np.int64)
    repetitions = np.asarray(mat["rerepetition"]).squeeze().astype(np.int64)

    if emg.ndim != 2:
        raise ValueError(f"Expected 2D EMG array in {mat_path}, got {emg.shape}")
    if labels.ndim != 1 or repetitions.ndim != 1:
        raise ValueError(f"Labels and repetitions must be 1D in {mat_path}.")
    if len(emg) != len(labels) or len(emg) != len(repetitions):
        raise ValueError(f"Length mismatch in {mat_path}.")
    if not np.isfinite(emg).all():
        raise ValueError(f"EMG contains NaN or infinite values in {mat_path}.")

    return emg, labels, repetitions


def select_channels(emg: np.ndarray, channels: list[int]) -> np.ndarray:
    """Select configured EMG channels."""
    if max(channels) >= emg.shape[1]:
        raise ValueError("Selected channel index exceeds available channels.")
    return emg[:, channels]

def bandpass_filter_emg(
    emg: np.ndarray, fs: int, lowcut: float, highcut: float, order: int
) -> np.ndarray:
    sos = butter(order, [lowcut, highcut], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, emg, axis=0).astype(np.float32)

def normalize_emg(
    emg: np.ndarray,
    repetitions: np.ndarray,
    train_repetitions: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit per-recording z-score statistics using training repetitions only."""
    train_mask = np.isin(repetitions, train_repetitions)
    if not np.any(train_mask):
        raise ValueError("No training samples found for normalization.")

    train_emg = emg[train_mask]
    mean = train_emg.mean(axis=0)
    std = train_emg.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    normalized = (emg - mean) / std
    return normalized, mean, std


# ============================================================
# 3. WINDOWING & FEATURE EXTRACTION
# ============================================================


def create_windows(
    emg: np.ndarray,
    labels: np.ndarray,
    repetitions: np.ndarray,
    fs: int,
    window_ms: int,
    stride_ms: int,
    min_label_purity: float,
    allowed_labels: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create valid single-repetition windows matching label purity and allowed_labels."""
    window_size = int(fs * window_ms / 1000)
    stride = int(fs * stride_ms / 1000)

    rep_windows = sliding_window_view(repetitions, window_size)[::stride]
    lbl_windows = sliding_window_view(labels, window_size)[::stride]
    sig_windows = sliding_window_view(emg, window_size, axis=0)[::stride]

    valid_rep = np.all(rep_windows == rep_windows[:, :1], axis=1)

    if min_label_purity >= 1.0:
        valid_lbl = np.all(lbl_windows == lbl_windows[:, :1], axis=1)
        window_labels = lbl_windows[:, 0]
    else:
        n_win = len(lbl_windows)
        valid_lbl = np.zeros(n_win, dtype=bool)
        window_labels = np.zeros(n_win, dtype=np.int64)
        for i in range(n_win):
            if not valid_rep[i]:
                continue
            uniq, counts = np.unique(lbl_windows[i], return_counts=True)
            best_idx = int(np.argmax(counts))
            if counts[best_idx] / window_size >= min_label_purity:
                valid_lbl[i] = True
                window_labels[i] = uniq[best_idx]

    valid_mask = valid_rep & valid_lbl
    if allowed_labels is not None:
        allowed_arr = np.asarray(sorted(allowed_labels), dtype=np.int64)
        valid_mask = valid_mask & np.isin(window_labels, allowed_arr)

    X = np.ascontiguousarray(sig_windows[valid_mask], dtype=np.float32)
    y = window_labels[valid_mask].astype(np.int64)
    reps = rep_windows[valid_mask, 0].astype(np.int64)
    return X, y, reps


def extract_features(
    X: np.ndarray,
    feature_threshold: float,
) -> np.ndarray:
    """Extract MAV, RMS, WL, ZC, SSC features from [N, channels, samples]."""
    mav = np.mean(np.abs(X), axis=2)
    rms = np.sqrt(np.mean(X ** 2, axis=2))
    wl = np.sum(np.abs(np.diff(X, axis=2)), axis=2)

    left = X[:, :, :-1]
    right = X[:, :, 1:]
    zc = np.sum(
        (left * right < 0) & (np.abs(right - left) >= feature_threshold),
        axis=2,
    )

    previous = X[:, :, 1:-1] - X[:, :, :-2]
    following = X[:, :, 1:-1] - X[:, :, 2:]
    ssc = np.sum(
        (previous * following > 0)
        & (np.abs(previous) >= feature_threshold)
        & (np.abs(following) >= feature_threshold),
        axis=2,
    )

    features = np.stack([mav, rms, wl, zc, ssc], axis=2)
    return features.reshape(len(X), -1).astype(np.float32)


# ============================================================
# 4. LABEL MAPPING & TRAINING BALANCING
# ============================================================


def map_and_filter_windows(
    X: np.ndarray,
    raw_y: np.ndarray,
    reps: np.ndarray,
    exercise: str,
    class_mapping: dict[int, int],
    train_repetitions: list[int],
    wrist_cfg: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map raw NinaPro IDs to configured target labels and tag wrist rejection."""
    keep_mask = np.zeros(len(raw_y), dtype=bool)
    mapped_y = np.full(len(raw_y), -1, dtype=np.int64)
    is_wrist_rejection = np.zeros(len(raw_y), dtype=bool)

    for src_id, target_id in class_mapping.items():
        mask = raw_y == int(src_id)
        keep_mask |= mask
        mapped_y[mask] = int(target_id)

    if wrist_cfg.get("enabled", False) and exercise == wrist_cfg.get("exercise"):
        wrist_src = [int(c) for c in wrist_cfg.get("source_classes", [])]
        wrist_target = int(wrist_cfg.get("target_class", 0))
        in_train = np.isin(reps, train_repetitions)
        wrist_mask = np.isin(raw_y, wrist_src) & in_train
        keep_mask |= wrist_mask
        mapped_y[wrist_mask] = wrist_target
        is_wrist_rejection[wrist_mask] = True

    return (
        X[keep_mask],
        mapped_y[keep_mask],
        reps[keep_mask],
        is_wrist_rejection[keep_mask],
    )


def balance_training_rest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    wrist_train_mask: np.ndarray,
    num_classes: int,
    balancing_cfg: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Undersample Rest relative to the mean active-class count."""
    rng = np.random.default_rng(int(balancing_cfg.get("seed", 42)))
    downsample_rest = bool(balancing_cfg.get("downsample_rest_train", True))
    wrist_cfg = balancing_cfg.get("wrist_rejection", {})
    wrist_fraction = float(wrist_cfg.get("fraction", 0.25))

    active_indices = np.where(y_train != 0)[0]
    natural_rest_indices = np.where((y_train == 0) & (~wrist_train_mask))[0]
    wrist_indices = np.where((y_train == 0) & wrist_train_mask)[0]

    active_counts = [int(np.sum(y_train == c)) for c in range(1, num_classes)]
    rest_multiplier = float(balancing_cfg.get("rest_multiplier", 3.0))
    target_rest_count = int(round(np.mean(active_counts) * rest_multiplier))

    n_wrist = 0
    selected_wrist = np.empty(0, dtype=np.int64)
    if len(wrist_indices) > 0 and wrist_fraction > 0:
        desired_wrist = int(round(len(wrist_indices) * wrist_fraction))
        max_wrist = int(round(target_rest_count * 0.25)) if downsample_rest else desired_wrist
        n_wrist = min(desired_wrist, max_wrist, len(wrist_indices))
        if n_wrist > 0:
            selected_wrist = rng.choice(wrist_indices, size=n_wrist, replace=False)

    if downsample_rest:
        n_natural_rest = max(0, min(len(natural_rest_indices), target_rest_count - n_wrist))
        selected_rest = rng.choice(
            natural_rest_indices, size=n_natural_rest, replace=False
        )
    else:
        selected_rest = natural_rest_indices

    selected_indices = np.concatenate([active_indices, selected_rest, selected_wrist])
    rng.shuffle(selected_indices)

    stats = {
        "raw_train_natural_rest": int(len(natural_rest_indices)),
        "raw_train_wrist_available": int(len(wrist_indices)),
        "target_rest_count": int(target_rest_count),
        "kept_natural_rest": int(len(selected_rest)),
        "kept_wrist_rejection": int(len(selected_wrist)),
        "active_class_mean_count": float(np.mean(active_counts)),
    }
    return X_train[selected_indices], y_train[selected_indices], selected_indices, stats


def print_distribution(
    name: str,
    labels: np.ndarray,
    num_classes: int,
    class_names: dict[str, str] | None = None,
) -> dict[str, int]:
    """Print window counts per class and verify all target classes exist."""
    counts = np.bincount(labels, minlength=num_classes)
    print(f"\n{name} class distribution (total={len(labels)}):")

    distribution = {}
    for class_id, count in enumerate(counts):
        label_name = (
            class_names.get(str(class_id), f"Class {class_id}")
            if class_names
            else f"Class {class_id}"
        )
        print(f"  {class_id} ({label_name:20s}): {count}")
        distribution[str(class_id)] = int(count)

    missing = np.arange(num_classes)[counts == 0]
    if len(missing) > 0:
        raise ValueError(f"{name} is missing classes: {missing.tolist()}")
    return distribution


# ============================================================
# 5. SAVE & LOAD PROCESSED DATA
# ============================================================


def save_processed_data(
    output_dir: Path,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cfg: dict,
    distributions: dict,
    balance_stats: dict,
    n_recordings: int,
    loso_train: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    subject_splits: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    windows_splits: tuple | None = None,
) -> Path:
    """Persist processed splits and metadata for downstream model training."""
    output_dir.mkdir(parents=True, exist_ok=True)

    split_arrays = {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
    }
    for name, array in split_arrays.items():
        np.save(output_dir / f"{name}.npy", array, allow_pickle=False)

    if loso_train is not None:
        X_train_all, y_train_all, subject_train_all = loso_train
        for name, array in {
            "X_train_unbalanced": X_train_all,
            "y_train_unbalanced": y_train_all,
            "subject_train_unbalanced": subject_train_all,
        }.items():
            np.save(output_dir / f"{name}.npy", array, allow_pickle=False)

    if subject_splits is not None:
        for split, subjects in zip(("train", "val", "test"), subject_splits):
            np.save(output_dir / f"subject_{split}.npy", subjects, allow_pickle=False)

    if windows_splits is not None:
        Xw_train, yw_train, subj_train, Xw_val, yw_val, subj_val, Xw_test, yw_test, subj_test = windows_splits
        windows_dir = Path(cfg["dataset"].get("windows_dir", "data/windows"))
        windows_dir.mkdir(parents=True, exist_ok=True)
        window_arrays = {
            "X_train": Xw_train,
            "y_train": yw_train,
            "subject_train": subj_train,
            "X_val": Xw_val,
            "y_val": yw_val,
            "subject_val": subj_val,
            "X_test": Xw_test,
            "y_test": yw_test,
            "subject_test": subj_test,
        }
        for name, array in window_arrays.items():
            np.save(windows_dir / f"{name}.npy", array, allow_pickle=False)

    metadata = {
        "dataset": cfg["dataset"],
        "preprocessing": cfg["preprocessing"],
        "class_mapping": cfg["class_mapping"],
        "balancing": cfg["balancing"],
        "balancing_stats": balance_stats,
        "split": cfg["split"],
        "n_recordings_processed": n_recordings,
        "shapes": {
            "X_train": list(X_train.shape),
            "y_train": list(y_train.shape),
            "X_val": list(X_val.shape),
            "y_val": list(y_val.shape),
            "X_test": list(X_test.shape),
            "y_test": list(y_test.shape),
        },
        "class_distributions": distributions,
    }

    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\n========== SAVED PROCESSED DATA ==========")
    print("Feature splits saved as uncompressed .npy files in:", output_dir)
    if windows_splits is not None:
        print("Window splits saved as uncompressed .npy files in:", windows_dir)
    print("Metadata saved to:", metadata_path)
    return output_dir


def run_preprocessing(config_path: str | Path = DEFAULT_CONFIG_PATH) -> Path:
    """Execute the full multi-subject preprocessing pipeline from data.yaml."""
    cfg = load_data_config(config_path)
    dataset_cfg = cfg["dataset"]
    prep_cfg = cfg["preprocessing"]
    filter_cfg = prep_cfg["bandpass"]
    split_cfg = cfg["split"]
    balancing_cfg = cfg["balancing"]
    wrist_cfg = balancing_cfg.get("wrist_rejection", {})
    class_mapping_cfg = cfg["class_mapping"]

    raw_dir = Path(dataset_cfg["raw_dir"])
    output_dir = Path(dataset_cfg["processed_dir"])
    fs = int(dataset_cfg["fs"])
    num_classes = int(dataset_cfg["num_classes"])
    class_names = dataset_cfg.get("class_names")

    train_reps = [int(r) for r in split_cfg["train_repetitions"]]
    val_reps = [int(r) for r in split_cfg["val_repetitions"]]
    test_reps = [int(r) for r in split_cfg["test_repetitions"]]
    channels = [int(c) for c in prep_cfg["channels"]]
    save_windows = bool(prep_cfg.get("save_windows", False))

    recordings = discover_recordings(
        raw_dir=raw_dir,
        subject_glob=dataset_cfg.get("subject_glob", "DB2_s*"),
        exercises=dataset_cfg["exercises"],
    )
    print(f"Discovered {len(recordings)} recordings in {raw_dir}")

    feat_chunks = []
    win_chunks = []
    y_chunks = []
    rep_chunks = []
    wrist_chunks = []
    subject_chunks = []

    for subject_name, exercise, mat_path in recordings:
        ex_map = {int(k): int(v) for k, v in class_mapping_cfg.get(exercise, {}).items()}
        allowed_raw = set(ex_map.keys())
        if wrist_cfg.get("enabled", False) and exercise == wrist_cfg.get("exercise"):
            allowed_raw.update(int(c) for c in wrist_cfg.get("source_classes", []))

        emg, labels, repetitions = load_recording(mat_path)
        emg_selected = select_channels(emg, channels=channels)
        emg_filtered = emg_selected
        if filter_cfg.get("enabled", True):
            emg_filtered = bandpass_filter_emg(
                emg_selected,
                fs=fs,
                lowcut=float(filter_cfg["lowcut_hz"]),
                highcut=float(filter_cfg["highcut_hz"]),
                order=int(filter_cfg["order"]),
            )
        emg_norm, _, _ = normalize_emg(
            emg_filtered, repetitions, train_repetitions=train_reps
        )

        X_win, raw_y_win, win_reps = create_windows(
            emg_norm,
            labels,
            repetitions,
            fs=fs,
            window_ms=int(prep_cfg["window_ms"]),
            stride_ms=int(prep_cfg["stride_ms"]),
            min_label_purity=float(prep_cfg["min_label_purity"]),
            allowed_labels=allowed_raw,
        )

        X_win, y_mapped, win_reps, is_wrist = map_and_filter_windows(
            X_win,
            raw_y_win,
            win_reps,
            exercise=exercise,
            class_mapping=ex_map,
            train_repetitions=train_reps,
            wrist_cfg=wrist_cfg,
        )
        if len(X_win) == 0:
            continue

        feats = extract_features(
            X_win, feature_threshold=float(prep_cfg["feature_threshold"])
        )
        feat_chunks.append(feats)
        if save_windows:
            win_chunks.append(X_win)
        y_chunks.append(y_mapped)
        rep_chunks.append(win_reps)
        wrist_chunks.append(is_wrist)
        subject_id = int(subject_name.split("s")[-1])
        subject_chunks.append(np.full(len(feats), subject_id, dtype=np.int16))
        print(f"  {subject_name} {exercise}: {len(feats)} windows")

    X_all = np.concatenate(feat_chunks, axis=0)
    y_all = np.concatenate(y_chunks, axis=0)
    reps_all = np.concatenate(rep_chunks, axis=0)
    wrist_all = np.concatenate(wrist_chunks, axis=0)
    subject_all = np.concatenate(subject_chunks, axis=0)

    train_mask = np.isin(reps_all, train_reps)
    val_mask = np.isin(reps_all, val_reps)
    test_mask = np.isin(reps_all, test_reps)

    X_train_raw, y_train_raw = X_all[train_mask], y_all[train_mask]
    wrist_train = wrist_all[train_mask]
    subject_train_raw = subject_all[train_mask]
    X_val, y_val = X_all[val_mask], y_all[val_mask]
    X_test, y_test = X_all[test_mask], y_all[test_mask]

    X_train, y_train, selected_train_indices, balance_stats = balance_training_rest(
        X_train_raw,
        y_train_raw,
        wrist_train_mask=wrist_train,
        num_classes=num_classes,
        balancing_cfg=balancing_cfg,
    )

    print("\n========== BALANCING SUMMARY ==========")
    for k, v in balance_stats.items():
        print(f"  {k}: {v}")

    distributions = {
        "train": print_distribution("Train", y_train, num_classes, class_names),
        "val": print_distribution("Val", y_val, num_classes, class_names),
        "test": print_distribution("Test", y_test, num_classes, class_names),
    }

    windows_splits = None
    if save_windows:
        Xw_all = np.concatenate(win_chunks, axis=0)
        # Note: if save_windows is enabled, apply the same train balancing indices
        windows_splits = (
            Xw_all[train_mask][selected_train_indices],
            y_train,
            subject_all[train_mask][selected_train_indices],
            Xw_all[val_mask],
            y_val,
            subject_all[val_mask],
            Xw_all[test_mask],
            y_test,
            subject_all[test_mask],
        )

    return save_processed_data(
        output_dir=output_dir,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        cfg=cfg,
        distributions=distributions,
        balance_stats=balance_stats,
        n_recordings=len(recordings),
        loso_train=(X_train_raw, y_train_raw, subject_train_raw),
        subject_splits=(
            subject_all[train_mask][selected_train_indices],
            subject_all[val_mask],
            subject_all[test_mask],
        ),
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
