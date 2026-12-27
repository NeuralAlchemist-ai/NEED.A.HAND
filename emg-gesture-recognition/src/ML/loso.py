"""Leave-one-subject-out evaluation for the feature-based ML models."""

import argparse
import copy
import csv
import tempfile
import time
from pathlib import Path

import mlflow
import numpy as np
import optuna
import yaml
from optuna.samplers import TPESampler
from sklearn.metrics import f1_score

from .baseline.models import get_model
from .baseline.tracking import (
    adjust_class0_probs,
    evaluate_split,
    setup_mlflow,
    tune_rest_prior_alpha,
)
from ..preprocess_pipiline import balance_training_rest
from .tuned.tune_model import suggest_params_from_space


BASELINE_CONFIGS = [
    "src/configs/baseline/random_forest.yaml",
    "src/configs/baseline/xgboost.yaml",
    "src/configs/baseline/lda.yaml",
    "src/configs/baseline/lightgbm.yaml",
    "src/configs/baseline/catboost.yaml",
]
TUNING_CONFIGS = [
    "src/configs/tuned/xgboost_tune.yaml",
    "src/configs/tuned/catboost_tune.yaml",
]


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_arrays(data_dir: Path) -> dict[str, np.ndarray]:
    names = (
        "X_train_unbalanced",
        "y_train_unbalanced",
        "subject_train_unbalanced",
        "X_val",
        "y_val",
        "subject_val",
        "X_test",
        "y_test",
        "subject_test",
    )
    missing = [name for name in names if not (data_dir / f"{name}.npy").is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing LOSO arrays in {data_dir}: {', '.join(missing)}. "
            "Run src.preprocess_pipiline first."
        )
    return {
        name: np.load(data_dir / f"{name}.npy", allow_pickle=False)
        for name in names
    }


def subject_scores(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict:
    """Return per-subject gesture macro F1 (excluding Rest) and Rest F1."""
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "gesture_macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=np.arange(1, num_classes),
                average="macro",
                zero_division=0,
            )
        ),
        "rest_f1": float(
            f1_score(y_true == 0, y_pred == 0, zero_division=0)
        ),
    }


def summarize_subjects(
    rows: list[dict], y_true: np.ndarray, raw_pred: np.ndarray, adjusted_pred: np.ndarray,
    num_classes: int,
) -> dict[str, float]:
    metrics = {
        **evaluate_split("loso_oof_raw", y_true, raw_pred, num_classes=num_classes),
        **evaluate_split(
            "loso_oof_adjusted", y_true, adjusted_pred, num_classes=num_classes
        ),
    }
    for metric in ("gesture_macro_f1", "rest_f1"):
        for version in ("raw", "adjusted"):
            values = np.asarray([row[f"{metric}_{version}"] for row in rows])
            metrics[f"loso_subject_mean_{metric}_{version}"] = float(values.mean())
            metrics[f"loso_subject_std_{metric}_{version}"] = float(values.std())
    return metrics


def run_model_loso(
    model_cfg: dict,
    data_cfg: dict,
    arrays: dict[str, np.ndarray],
    num_classes: int,
    experiment_name: str,
    stage: str,
    tune_cfg: dict | None = None,
    n_trials: int = 0,
    max_estimators: int = 200,
    max_depth: int = 6,
) -> dict[str, float]:
    model_name = model_cfg["name"]
    fold_subjects = np.unique(arrays["subject_test"])
    all_y, all_raw, all_adjusted = [], [], []
    subject_rows = []
    mlflow.set_experiment(experiment_name)

    run_suffix = f"_gesture_f1_{n_trials}trial" if tune_cfg is not None else ""
    with mlflow.start_run(run_name=f"{model_name}_loso{run_suffix}"):
        mlflow.set_tags(
            {
                "dataset": data_cfg["dataset"]["name"],
                "stage": stage,
                "split_method": "leave_one_subject_out",
                "num_classes": str(num_classes),
                "normalization": "per-recording z-score fit on that subject's repetitions 0-4",
            }
        )
        mlflow.log_params(
            {
                "model_name": model_name,
                "loso.folds": int(len(fold_subjects)),
                "loso.validation": "repetition 5 from the 19 training subjects",
                "loso.test": "repetition 6 from the held-out subject",
                "loso.train": "repetitions 0-4 from the 19 training subjects",
                **(
                    {"tuning.trials_per_fold": int(n_trials)}
                    if tune_cfg is not None
                    else {}
                ),
                **(
                    {
                        "tuning.max_estimators": int(max_estimators),
                        "tuning.max_depth": int(max_depth),
                        "tuning.selection": "validation gesture macro F1 excluding Rest across the 19 training subjects",
                    }
                    if tune_cfg is not None
                    else {}
                ),
            }
        )

        for fold_index, test_subject in enumerate(fold_subjects, start=1):
            train_mask = arrays["subject_train_unbalanced"] != test_subject
            val_mask = arrays["subject_val"] != test_subject
            test_mask = arrays["subject_test"] == test_subject
            X_train, y_train = (
                arrays["X_train_unbalanced"][train_mask],
                arrays["y_train_unbalanced"][train_mask],
            )
            X_val, y_val = arrays["X_val"][val_mask], arrays["y_val"][val_mask]
            X_test, y_test = arrays["X_test"][test_mask], arrays["y_test"][test_mask]
            if not len(X_train) or not len(X_val) or not len(X_test):
                raise ValueError(f"LOSO fold for subject {test_subject} has an empty split.")

            balance_cfg = data_cfg["balancing"]
            X_train, y_train, _, _ = balance_training_rest(
                X_train,
                y_train,
                wrist_train_mask=np.zeros(len(y_train), dtype=bool),
                num_classes=num_classes,
                balancing_cfg=balance_cfg,
            )

            fold_model_cfg = model_cfg
            best_params = None
            if tune_cfg is not None:
                tune_model_cfg = tune_cfg["model"]
                fixed_params = tune_model_cfg.get("fixed_params") or {}
                search_space = copy.deepcopy(tune_model_cfg["search_space"])
                # Bound each nested LOSO trial so the 20-fold search is practical.
                for param_name, cap in (("n_estimators", max_estimators), ("iterations", max_estimators),
                                        ("max_depth", max_depth), ("depth", max_depth)):
                    spec = search_space.get(param_name)
                    if spec is not None and spec["type"].lower() == "int":
                        spec["high"] = min(int(spec["high"]), cap)
                        spec["low"] = min(int(spec["low"]), int(spec["high"]))
                        if "step" in spec:
                            spec["step"] = min(int(spec["step"]), int(spec["high"]) - int(spec["low"]) or 1)
                trial_fixed_params = dict(fixed_params)
                if model_name == "xgboost":
                    trial_fixed_params["n_jobs"] = min(int(trial_fixed_params.get("n_jobs", 4)), 4)
                elif model_name == "catboost":
                    trial_fixed_params["thread_count"] = min(int(trial_fixed_params.get("thread_count", 4)), 4)
                sampler = TPESampler(
                    seed=int(tune_cfg["tuning"].get("seed", 42)) + int(test_subject)
                )
                study = optuna.create_study(
                    direction=tune_cfg["tuning"].get("direction", "maximize"),
                    sampler=sampler,
                )

                def objective(trial):
                    params = {**trial_fixed_params, **suggest_params_from_space(trial, search_space)}
                    trial_model = get_model({"name": model_name, "params": params})
                    trial_model.fit(X_train, y_train)
                    val_pred = np.asarray(trial_model.predict(X_val)).ravel()
                    if tune_cfg["tuning"].get("metric", "val_f1_macro") == "val_f1_macro":
                        return float(
                            f1_score(
                                y_val,
                                val_pred,
                                labels=np.arange(1, num_classes),
                                average="macro",
                                zero_division=0,
                            )
                        )
                    raise ValueError("LOSO tuning currently supports val_f1_macro only.")

                study.optimize(
                    objective,
                    n_trials=n_trials,
                    timeout=tune_cfg["tuning"].get("timeout_sec"),
                )
                best_params = {**trial_fixed_params, **study.best_params}
                fold_model_cfg = {"name": model_name, "params": best_params}

            model = get_model(fold_model_cfg)
            fit_started = time.perf_counter()
            model.fit(X_train, y_train)
            fit_time = time.perf_counter() - fit_started
            raw_pred = np.asarray(model.predict(X_test)).ravel()
            val_probs = model.predict_proba(X_val) if hasattr(model, "predict_proba") else None
            test_probs = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

            alpha = 1.0
            adjusted_pred = raw_pred
            if val_probs is not None and test_probs is not None:
                alpha = tune_rest_prior_alpha(val_probs, y_val, num_classes=num_classes)
                adjusted_pred = np.argmax(adjust_class0_probs(test_probs, alpha), axis=1)

            raw_score = subject_scores(y_test, raw_pred, num_classes)
            adjusted_score = subject_scores(y_test, adjusted_pred, num_classes)
            row = {
                "subject_id": int(test_subject),
                "n_test_windows": int(len(y_test)),
                "accuracy_raw": raw_score["accuracy"],
                "gesture_macro_f1_raw": raw_score["gesture_macro_f1"],
                "rest_f1_raw": raw_score["rest_f1"],
                "accuracy_adjusted": adjusted_score["accuracy"],
                "gesture_macro_f1_adjusted": adjusted_score["gesture_macro_f1"],
                "rest_f1_adjusted": adjusted_score["rest_f1"],
                "rest_alpha": float(alpha),
                "fit_time_sec": float(fit_time),
            }
            subject_rows.append(row)
            all_y.append(y_test)
            all_raw.append(raw_pred)
            all_adjusted.append(adjusted_pred)

            metric_prefix = f"subject_{int(test_subject):02d}"
            mlflow.log_metrics(
                {
                    f"{metric_prefix}_accuracy_raw": raw_score["accuracy"],
                    f"{metric_prefix}_gesture_macro_f1_raw": raw_score["gesture_macro_f1"],
                    f"{metric_prefix}_rest_f1_raw": raw_score["rest_f1"],
                    f"{metric_prefix}_accuracy_adjusted": adjusted_score["accuracy"],
                    f"{metric_prefix}_gesture_macro_f1_adjusted": adjusted_score["gesture_macro_f1"],
                    f"{metric_prefix}_rest_f1_adjusted": adjusted_score["rest_f1"],
                    f"{metric_prefix}_rest_alpha": float(alpha),
                    f"{metric_prefix}_fit_time_sec": float(fit_time),
                }
            )
            if best_params is not None:
                mlflow.log_params(
                    {f"subject_{int(test_subject):02d}.{key}": value for key, value in best_params.items()}
                )
            print(
                f"[{model_name} LOSO {fold_index}/{len(fold_subjects)} s{int(test_subject):02d}] "
                f"gesture F1 raw={raw_score['gesture_macro_f1']:.4f}, "
                f"adjusted={adjusted_score['gesture_macro_f1']:.4f}; "
                f"Rest F1={raw_score['rest_f1']:.4f}->{adjusted_score['rest_f1']:.4f}"
            )

        oof_y = np.concatenate(all_y)
        oof_raw = np.concatenate(all_raw)
        oof_adjusted = np.concatenate(all_adjusted)
        final_metrics = summarize_subjects(
            subject_rows, oof_y, oof_raw, oof_adjusted, num_classes
        )
        mlflow.log_metrics(final_metrics)
        with tempfile.TemporaryDirectory() as temp_dir:
            report_path = Path(temp_dir) / f"{model_name}_loso_per_subject.csv"
            with report_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(subject_rows[0]))
                writer.writeheader()
                writer.writerows(subject_rows)
            mlflow.log_artifact(str(report_path), artifact_path="loso")

    print(
        f"[{model_name} LOSO] mean subject gesture macro F1: "
        f"raw={final_metrics['loso_subject_mean_gesture_macro_f1_raw']:.4f}, "
        f"adjusted={final_metrics['loso_subject_mean_gesture_macro_f1_adjusted']:.4f}; "
        f"mean Rest F1 raw={final_metrics['loso_subject_mean_rest_f1_raw']:.4f}, "
        f"adjusted={final_metrics['loso_subject_mean_rest_f1_adjusted']:.4f}"
    )
    return final_metrics


def main():
    parser = argparse.ArgumentParser(description="Run 20-fold leave-one-subject-out ML evaluation.")
    parser.add_argument("--data-config", default="src/configs/data.yaml")
    parser.add_argument("--n-trials", type=int, default=3)
    parser.add_argument("--baseline-configs", nargs="*", default=BASELINE_CONFIGS)
    parser.add_argument("--tuning-configs", nargs="+", default=TUNING_CONFIGS)
    parser.add_argument("--max-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=6)
    args = parser.parse_args()
    if args.n_trials < 1:
        parser.error("--n-trials must be positive")
    if args.max_estimators < 1 or args.max_depth < 1:
        parser.error("--max-estimators and --max-depth must be positive")

    data_cfg = load_config(args.data_config)
    dataset_cfg = data_cfg["dataset"]
    num_classes = int(dataset_cfg["num_classes"])
    data_dir = Path(dataset_cfg["processed_dir"])
    arrays = load_arrays(data_dir)
    for name in ("y_train_unbalanced", "subject_train_unbalanced", "y_val", "subject_val", "y_test", "subject_test"):
        if arrays[name].ndim != 1:
            raise ValueError(f"Expected {name} to be one-dimensional, got {arrays[name].shape}.")
    for x_name, y_name, subject_name in (
        ("X_train_unbalanced", "y_train_unbalanced", "subject_train_unbalanced"),
        ("X_val", "y_val", "subject_val"),
        ("X_test", "y_test", "subject_test"),
    ):
        if not (len(arrays[x_name]) == len(arrays[y_name]) == len(arrays[subject_name])):
            raise ValueError(f"Mismatched row counts for {x_name}, {y_name}, and {subject_name}.")

    tracking_uri = "sqlite:///../mlflow.db"
    for config_path in args.baseline_configs:
        cfg = load_config(config_path)
        setup_mlflow(cfg.get("tracking_uri", tracking_uri), "emg-gesture-recognition-8class-loso-baseline")
        run_model_loso(
            cfg["model"], data_cfg, arrays, num_classes,
            "emg-gesture-recognition-8class-loso-baseline", "baseline",
        )

    for config_path in args.tuning_configs:
        cfg = load_config(config_path)
        setup_mlflow(cfg.get("tracking_uri", tracking_uri), "emg-gesture-recognition-8class-loso-tuned")
        run_model_loso(
            {"name": cfg["model"]["name"], "params": cfg["model"].get("fixed_params", {})},
            data_cfg, arrays, num_classes,
            "emg-gesture-recognition-8class-loso-tuned", "tuned", tune_cfg=cfg,
            n_trials=args.n_trials, max_estimators=args.max_estimators, max_depth=args.max_depth,
        )


if __name__ == "__main__":
    main()
