import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import mlflow
import numpy as np
import yaml

from .models import get_model
from .tracking import (
    evaluate_split,
    evaluate_with_prior_adjustment,
    flatten_dict,
    log_evaluation_artifacts,
    log_trained_model,
    setup_mlflow,
)

DEFAULT_CONFIGS = [
    "src/configs/baseline/random_forest.yaml",
    "src/configs/baseline/xgboost.yaml",
    "src/configs/baseline/lda.yaml",
    "src/configs/baseline/svm.yaml",
    "src/configs/baseline/lightgbm.yaml",
    "src/configs/baseline/catboost.yaml",
]


def load_saved_data(processed_dir: Path) -> tuple:
    """Read preprocessed feature splits saved by preprocess_pipiline.py."""
    split_names = ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test")
    missing = [name for name in split_names if not (processed_dir / f"{name}.npy").exists()]
    if missing:
        raise FileNotFoundError(
            f"Preprocessed split files missing in {processed_dir}: {', '.join(missing)}. "
            "Run src/preprocess_pipiline.py first."
        )
    X_train, y_train, X_val, y_val, X_test, y_test = (
        np.load(processed_dir / f"{name}.npy", allow_pickle=False)
        for name in split_names
    )

    metadata_path = processed_dir / "metadata.json"
    metadata = {}
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    return X_train, y_train, X_val, y_val, X_test, y_test, metadata


def run_training(config_path: str | Path) -> dict:
    """Train and evaluate one baseline model and track the run in MLflow."""
    resolved_model_cfg = Path(config_path)
    with open(resolved_model_cfg, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    resolved_data_cfg = Path(cfg["data_config"])
    with open(resolved_data_cfg, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    dataset_cfg = data_cfg["dataset"]
    processed_dir = Path(dataset_cfg["processed_dir"])
    num_classes = int(dataset_cfg["num_classes"])

    X_train, y_train, X_val, y_val, X_test, y_test, metadata = load_saved_data(
        processed_dir
    )

    tracking_uri = setup_mlflow(
        tracking_uri=cfg.get("tracking_uri", "sqlite:///../mlflow.db"),
        experiment_name=cfg["experiment_name"],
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
