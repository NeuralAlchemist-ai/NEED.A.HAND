import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import mlflow
import numpy as np
import yaml

ML_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = Path(__file__).resolve().parents[2]
PROJECT_DIR = Path(__file__).resolve().parents[3]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from baseline.models import get_model
from baseline.tracking import (
    evaluate_split,
    evaluate_with_prior_adjustment,
    flatten_dict,
    log_evaluation_artifacts,
    log_trained_model,
    setup_mlflow,
)

DEFAULT_CONFIGS = [
    "configs/baseline/random_forest.yaml",
    "configs/baseline/xgboost.yaml",
    "configs/baseline/lda.yaml",
    "configs/baseline/svm.yaml",
    "configs/baseline/lightgbm.yaml",
    "configs/baseline/catboost.yaml",
]


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve relative paths against the emg-gesture-recognition root."""
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_DIR / path


def resolve_config_path(
    config_path: str | Path, relative_to: Path | None = None
) -> Path:
    """Resolve a config path from relative_to, cwd, src/, src/configs/, or project root."""
    path = Path(config_path)
    if path.is_absolute():
        return path
    bases = [b for b in (relative_to, Path.cwd(), SRC_DIR, SRC_DIR / "configs", PROJECT_DIR) if b is not None]
    for base in bases:
        candidate = base / path
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Config file not found: {config_path}")


def load_saved_data(processed_dir: Path) -> tuple:
    """Read preprocessed feature splits saved by preprocess_pipiline.py."""
    features_path = processed_dir / "features.npz"
    if not features_path.exists():
        raise FileNotFoundError(
            f"Preprocessed data file not found at {features_path}. "
            "Run src/preprocess_pipiline.py first."
        )

    with np.load(features_path, allow_pickle=False) as data:
        X_train = data["X_train"]
        y_train = data["y_train"]
        X_val = data["X_val"]
        y_val = data["y_val"]
        X_test = data["X_test"]
        y_test = data["y_test"]

    metadata_path = processed_dir / "metadata.json"
    metadata = {}
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    return X_train, y_train, X_val, y_val, X_test, y_test, metadata


def run_training(config_path: str | Path) -> dict:
    """Train and evaluate one baseline model and track the run in MLflow."""
    resolved_model_cfg = resolve_config_path(config_path)
    with open(resolved_model_cfg, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    resolved_data_cfg = resolve_config_path(
        cfg["data_config"], relative_to=resolved_model_cfg.parent
    )
    with open(resolved_data_cfg, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    dataset_cfg = data_cfg["dataset"]
    processed_dir = resolve_project_path(dataset_cfg["processed_dir"])
    num_classes = int(dataset_cfg["num_classes"])

    X_train, y_train, X_val, y_val, X_test, y_test, metadata = load_saved_data(
        processed_dir
    )

    tracking_uri = setup_mlflow(
        tracking_uri=cfg.get("tracking_uri", "sqlite:///mlflow.db"),
        experiment_name=cfg["experiment_name"],
        project_dir=PROJECT_DIR,
    )

    model_cfg = cfg["model"]
    model_name = model_cfg["name"]
    model = get_model(model_cfg)

    with mlflow.start_run(run_name=model_name):
        mlflow.set_tags(
            {
                "model_name": model_name,
                "dataset": dataset_cfg["name"],
                "stage": "baseline",
                "num_classes": str(num_classes),
            }
        )

        params = {
            "model_name": model_name,
            **flatten_dict(model_cfg.get("params") or {}, prefix="model"),
            **flatten_dict(data_cfg, prefix="data"),
            "data.n_train": int(len(X_train)),
            "data.n_val": int(len(X_val)),
            "data.n_test": int(len(X_test)),
            "data.n_features": int(X_train.shape[1]),
        }
        mlflow.log_params(params)

        start_time = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time_sec = time.perf_counter() - start_time

        train_preds = np.asarray(model.predict(X_train)).ravel()
        val_preds = np.asarray(model.predict(X_val)).ravel()
        test_preds = np.asarray(model.predict(X_test)).ravel()

        has_proba = hasattr(model, "predict_proba")
        val_probs = model.predict_proba(X_val) if has_proba else None
        test_probs = model.predict_proba(X_test) if has_proba else None

        metrics = {
            "fit_time_sec": float(fit_time_sec),
            **evaluate_split("train", y_train, train_preds, num_classes=num_classes),
            **evaluate_split(
                "val", y_val, val_preds, val_probs, num_classes=num_classes
            ),
            **evaluate_split(
                "test", y_test, test_preds, test_probs, num_classes=num_classes
            ),
        }

        if val_probs is not None and test_probs is not None:
            best_alpha, adj_metrics = evaluate_with_prior_adjustment(
                y_val, val_probs, y_test, test_probs, model_name, num_classes=num_classes
            )
            metrics.update(adj_metrics)

        mlflow.log_metrics(metrics)

        mlflow.log_artifact(str(resolved_model_cfg), artifact_path="configs")
        mlflow.log_artifact(str(resolved_data_cfg), artifact_path="configs")
        metadata_path = processed_dir / "metadata.json"
        if metadata_path.exists():
            mlflow.log_artifact(str(metadata_path), artifact_path="data")

        log_evaluation_artifacts("val", y_val, val_preds, model_name, num_classes)
        log_evaluation_artifacts("test", y_test, test_preds, model_name, num_classes)
        log_trained_model(model, X_train[:5], train_preds[:5])

    adj_msg = (
        f" | Bayes(alpha={metrics['bayes_alpha']:.2f}): "
        f"val_acc={metrics['val_adj_accuracy']:.4f}, "
        f"val_f1_macro={metrics['val_adj_f1_macro']:.4f}, "
        f"test_acc={metrics['test_adj_accuracy']:.4f}, "
        f"test_f1_macro={metrics['test_adj_f1_macro']:.4f}"
        if "bayes_alpha" in metrics
        else ""
    )
    print(
        f"[{model_name}] "
        f"val_acc={metrics['val_accuracy']:.4f}, "
        f"val_f1_macro={metrics['val_f1_macro']:.4f}, "
        f"test_acc={metrics['test_accuracy']:.4f}, "
        f"test_f1_macro={metrics['test_f1_macro']:.4f}, "
        f"fit_time={fit_time_sec:.2f}s"
        f"{adj_msg}"
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Train EMG gesture recognition baseline models with MLflow tracking."
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=DEFAULT_CONFIGS,
        help="One or more model YAML config paths.",
    )
    args = parser.parse_args()

    for config_path in args.configs:
        run_training(config_path)


if __name__ == "__main__":
    main()
