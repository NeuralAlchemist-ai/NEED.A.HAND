import argparse
import json
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import mlflow
import numpy as np
import optuna
import yaml
from optuna.samplers import TPESampler

from ..baseline.models import get_model
from ..baseline.tracking import (
    evaluate_split,
    evaluate_with_prior_adjustment,
    flatten_dict,
    log_evaluation_artifacts,
    log_trained_model,
    setup_mlflow,
)

DEFAULT_TUNE_CONFIGS = [
    "src/configs/tuned/xgboost_tune.yaml",
    "src/configs/tuned/catboost_tune.yaml",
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


def suggest_params_from_space(trial: optuna.Trial, search_space: dict) -> dict:
    """Sample hyperparameters from a declarative YAML search space."""
    suggested = {}
    for name, spec in search_space.items():
        param_type = spec["type"].lower()
        if param_type == "int":
            suggested[name] = trial.suggest_int(
                name,
                int(spec["low"]),
                int(spec["high"]),
                step=int(spec.get("step", 1)),
                log=bool(spec.get("log", False)),
            )
        elif param_type == "float":
            suggested[name] = trial.suggest_float(
                name,
                float(spec["low"]),
                float(spec["high"]),
                step=spec.get("step"),
                log=bool(spec.get("log", False)),
            )
        elif param_type == "categorical":
            suggested[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"Unsupported parameter type '{param_type}' for '{name}'.")
    return suggested


def save_best_config(
    output_path: Path,
    tune_cfg: dict,
    best_params: dict,
) -> Path:
    """Write the best tuned parameters as a standalone model YAML config."""
    best_cfg = {
        "experiment_name": tune_cfg["experiment_name"],
        "tracking_uri": tune_cfg.get("tracking_uri", "sqlite:///../mlflow.db"),
        "data_config": "src/configs/data.yaml",
        "model": {
            "name": tune_cfg["model"]["name"],
            "params": best_params,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(best_cfg, f, sort_keys=False)
    return output_path


def run_tuning(
    config_path: str | Path,
    n_trials_override: int | None = None,
) -> dict:
    """Run Optuna TPE hyperparameter tuning for one model config and log to MLflow."""
    resolved_tune_cfg = Path(config_path)
    with open(resolved_tune_cfg, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    resolved_data_cfg = Path(cfg["data_config"])
    with open(resolved_data_cfg, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    dataset_cfg = data_cfg["dataset"]
    processed_dir = Path(dataset_cfg["processed_dir"])
    num_classes = int(dataset_cfg["num_classes"])

    X_train, y_train, X_val, y_val, X_test, y_test, _ = load_saved_data(processed_dir)

    tuning_cfg = cfg["tuning"]
    model_cfg = cfg["model"]
    model_name = model_cfg["name"]
    fixed_params = model_cfg.get("fixed_params") or {}
    search_space = model_cfg["search_space"]

    n_trials = int(
        n_trials_override if n_trials_override is not None else tuning_cfg["n_trials"]
    )
    target_metric = tuning_cfg.get("metric", "val_f1_macro")
    direction = tuning_cfg.get("direction", "maximize")
    seed = int(tuning_cfg.get("seed", 42))
    timeout = tuning_cfg.get("timeout_sec")

    tracking_uri = setup_mlflow(
        tracking_uri=cfg.get("tracking_uri", "sqlite:///../mlflow.db"),
        experiment_name=cfg["experiment_name"],
    )

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = TPESampler(seed=seed)
    study = optuna.create_study(
        study_name=f"{model_name}_tpe",
        direction=direction,
        sampler=sampler,
    )

    with mlflow.start_run(run_name=f"{model_name}_tpe_study"):
        mlflow.set_tags(
            {
                "model_name": model_name,
                "dataset": dataset_cfg["name"],
                "stage": "tuned",
                "tuner": "optuna_tpe",
                "num_classes": str(num_classes),
            }
        )

        def objective(trial: optuna.Trial) -> float:
            sampled_params = suggest_params_from_space(trial, search_space)
            params = {**fixed_params, **sampled_params}
            model = get_model({"name": model_name, "params": params})

            t0 = time.perf_counter()
            model.fit(X_train, y_train)
            trial_fit_time = time.perf_counter() - t0

            val_preds = np.asarray(model.predict(X_val)).ravel()
            val_probs = (
                model.predict_proba(X_val) if hasattr(model, "predict_proba") else None
            )
            val_metrics = evaluate_split(
                "val", y_val, val_preds, val_probs, num_classes=num_classes
            )

            score = float(val_metrics[target_metric])
            mlflow.log_metric(f"trial_{target_metric}", score, step=trial.number)
            mlflow.log_metric("trial_val_accuracy", val_metrics["val_accuracy"], step=trial.number)
            mlflow.log_metric("trial_fit_time_sec", trial_fit_time, step=trial.number)
            trial.set_user_attr("val_metrics", val_metrics)
            return score

        study_start = time.perf_counter()
        study.optimize(objective, n_trials=n_trials, timeout=timeout)
        study_duration = time.perf_counter() - study_start

        best_params = {**fixed_params, **study.best_params}
        best_model = get_model({"name": model_name, "params": best_params})

        fit_start = time.perf_counter()
        best_model.fit(X_train, y_train)
        best_fit_time = time.perf_counter() - fit_start

        train_preds = np.asarray(best_model.predict(X_train)).ravel()
        val_preds = np.asarray(best_model.predict(X_val)).ravel()
        test_preds = np.asarray(best_model.predict(X_test)).ravel()

        has_proba = hasattr(best_model, "predict_proba")
        val_probs = best_model.predict_proba(X_val) if has_proba else None
        test_probs = best_model.predict_proba(X_test) if has_proba else None

        final_metrics = {
            "study_duration_sec": float(study_duration),
            "n_trials": int(len(study.trials)),
            "best_trial_number": int(study.best_trial.number),
            "fit_time_sec": float(best_fit_time),
            **evaluate_split("train", y_train, train_preds, num_classes=num_classes),
            **evaluate_split(
                "val", y_val, val_preds, val_probs, num_classes=num_classes
            ),
            **evaluate_split(
                "test", y_test, test_preds, test_probs, num_classes=num_classes
            ),
        }

        if val_probs is not None and test_probs is not None:
            _, adj_metrics = evaluate_with_prior_adjustment(
                y_val,
                val_probs,
                y_test,
                test_probs,
                f"{model_name}_tuned",
                num_classes=num_classes,
            )
            final_metrics.update(adj_metrics)

        mlflow.log_params(
            {
                "model_name": model_name,
                "tuning.sampler": "TPESampler",
                "tuning.n_trials": n_trials,
                "tuning.target_metric": target_metric,
                "tuning.seed": seed,
                **flatten_dict(best_params, prefix="best_model"),
                **flatten_dict(data_cfg, prefix="data"),
                "data.n_train": int(len(X_train)),
                "data.n_val": int(len(X_val)),
                "data.n_test": int(len(X_test)),
                "data.n_features": int(X_train.shape[1]),
            }
        )
        mlflow.log_metrics(final_metrics)

        best_cfg_rel = cfg.get("best_config_output", f"{model_name}_best.yaml")
        best_cfg_path = save_best_config(
            output_path=resolved_tune_cfg.parent / best_cfg_rel,
            tune_cfg=cfg,
            best_params=best_params,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            trials_df = study.trials_dataframe()
            trials_csv = Path(tmpdir) / f"{model_name}_optuna_trials.csv"
            trials_df.to_csv(trials_csv, index=False)
            mlflow.log_artifact(str(trials_csv), artifact_path="tuning")

        mlflow.log_artifact(str(resolved_tune_cfg), artifact_path="configs")
        mlflow.log_artifact(str(best_cfg_path), artifact_path="configs")
        mlflow.log_artifact(str(resolved_data_cfg), artifact_path="configs")
        metadata_path = processed_dir / "metadata.json"
        if metadata_path.exists():
            mlflow.log_artifact(str(metadata_path), artifact_path="data")

        log_evaluation_artifacts("val", y_val, val_preds, f"{model_name}_tuned", num_classes)
        log_evaluation_artifacts("test", y_test, test_preds, f"{model_name}_tuned", num_classes)
        log_trained_model(best_model, X_train[:5], train_preds[:5])

    adj_msg = (
        f" | Bayes(alpha={final_metrics['bayes_alpha']:.2f}): "
        f"val_acc={final_metrics['val_adj_accuracy']:.4f}, "
        f"val_f1_macro={final_metrics['val_adj_f1_macro']:.4f}, "
        f"test_acc={final_metrics['test_adj_accuracy']:.4f}, "
        f"test_f1_macro={final_metrics['test_adj_f1_macro']:.4f}"
        if "bayes_alpha" in final_metrics
        else ""
    )
    print(
        f"[{model_name} TPE] best_trial={study.best_trial.number}/{n_trials - 1}, "
        f"val_acc={final_metrics['val_accuracy']:.4f}, "
        f"val_f1_macro={final_metrics['val_f1_macro']:.4f}, "
        f"test_acc={final_metrics['test_accuracy']:.4f}, "
        f"test_f1_macro={final_metrics['test_f1_macro']:.4f}, "
        f"study_time={study_duration:.1f}s "
        f"(saved: {best_cfg_path.name}, MLflow: {tracking_uri})"
        f"{adj_msg}"
    )
    return final_metrics


def main():
    parser = argparse.ArgumentParser(
        description="Run Optuna TPE hyperparameter tuning for EMG gesture recognition."
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=DEFAULT_TUNE_CONFIGS,
        help="One or more tuning YAML config paths.",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=None,
        help="Optional override for number of Optuna trials per config.",
    )
    args = parser.parse_args()

    for config_path in args.configs:
        run_tuning(config_path, n_trials_override=args.n_trials)


if __name__ == "__main__":
    main()
