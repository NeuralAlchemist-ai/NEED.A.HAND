"""Run every held-out subject fold for a window-based DL model."""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "src/configs/deep_learning/emg_cnn_gru.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a DL model once per held-out subject."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--subjects",
        type=int,
        nargs="*",
        default=None,
        help="Optional subject IDs to run; defaults to every subject in subject_test.npy.",
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional epoch cap; defaults to the model config's training.epochs.",
    )
    args = parser.parse_args()

    config_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    with config_path.open("r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    data_dir = args.data_dir or Path(cfg["data"]["data_dir"])
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    subjects = args.subjects
    if subjects is None:
        subject_path = data_dir / "subject_test.npy"
        if not subject_path.is_file():
            raise FileNotFoundError(
                f"Missing {subject_path}; rerun src.preprocess_pipiline to save subject IDs."
            )
        subjects = np.unique(np.load(subject_path, allow_pickle=False)).tolist()

    if not subjects:
        raise ValueError("No LOSO subjects selected.")
    print(
        f"Running {cfg['model']['arch']} LOSO for {len(subjects)} subject(s); "
        f"MLflow experiment: {cfg['experiment_name']}_loso"
    )
    for subject_id in subjects:
        command = [
            sys.executable,
            "-m",
            "src.DL.train",
            "--config",
            str(config_path),
            "--data-dir",
            str(data_dir),
            "--loso-subject",
            str(subject_id),
            "--num-workers",
            str(args.num_workers),
        ]
        if args.epochs is not None:
            command.extend(("--epochs", str(args.epochs)))
        print(f"\n=== LOSO held-out subject {subject_id} ===", flush=True)
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
