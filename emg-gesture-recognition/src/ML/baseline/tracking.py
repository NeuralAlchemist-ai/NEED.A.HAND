import tempfile
from pathlib import Path

import matplotlib
import mlflow
import mlflow.sklearn
import numpy as np
from mlflow.models import infer_signature
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def resolve_tracking_uri(tracking_uri: str, project_dir: Path) -> str:
    """Resolve relative SQLite MLflow tracking URIs against project_dir."""
    prefix = "sqlite:///"
    if tracking_uri.startswith(prefix):
        db_part = tracking_uri[len(prefix) :]
        if not db_part.startswith("/") and db_part != ":memory:":
            db_path = (project_dir / db_part).resolve()
            return f"{prefix}{db_path}"
    return tracking_uri


def setup_mlflow(tracking_uri: str, experiment_name: str, project_dir: Path) -> str:
    """Configure MLflow SQLite tracking and artifact storage for the project."""
    resolved_uri = resolve_tracking_uri(tracking_uri, project_dir)
    mlflow.set_tracking_uri(resolved_uri)

    artifact_dir = (project_dir / "mlartifacts").resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)

    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        mlflow.create_experiment(
            name=experiment_name,
            artifact_location=artifact_dir.as_uri(),
        )
    mlflow.set_experiment(experiment_name)
    return resolved_uri


def flatten_dict(data: dict, prefix: str = "") -> dict:
    """Flatten nested config dicts into MLflow-safe parameter strings."""
    flat = {}
    for key, value in data.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(flatten_dict(value, prefix=full_key))
        elif isinstance(value, list):
            flat[full_key] = ",".join(str(v) for v in value)
        else:
            flat[full_key] = "None" if value is None else value
    return flat


def evaluate_split(
    split_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    num_classes: int = 18,
) -> dict:
    """Compute multi-class evaluation metrics prefixed by split_name."""
    metrics = {
        f"{split_name}_accuracy": float(accuracy_score(y_true, y_pred)),
        f"{split_name}_balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        f"{split_name}_f1_macro": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        f"{split_name}_f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
    }
    if y_prob is not None:
        metrics[f"{split_name}_log_loss"] = float(
            log_loss(y_true, y_prob, labels=np.arange(num_classes))
        )
    return metrics


def adjust_class0_probs(probs: np.ndarray, alpha: float) -> np.ndarray:
    """Apply Bayes prior boost alpha to Class 0 (Rest) and renormalize."""
    adjusted = np.array(probs, dtype=np.float64, copy=True)
    adjusted[:, 0] *= float(alpha)
    row_sums = adjusted.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums <= 0.0, 1.0, row_sums)
    return adjusted / row_sums


def tune_rest_prior_alpha(
    val_probs: np.ndarray,
    y_val: np.ndarray,
    num_classes: int = 6,
    alphas: np.ndarray | None = None,
) -> float:
    """Tune Class 0 prior multiplier alpha on validation probabilities by Macro F1."""
    if alphas is None:
        alphas = np.unique(np.concatenate([[1.0], np.geomspace(0.5, 40.0, 80)]))

    best_alpha = 1.0
    best_score = -1.0
    for alpha in alphas:
        adj_probs = adjust_class0_probs(val_probs, float(alpha))
        preds = np.argmax(adj_probs, axis=1)
        score = float(f1_score(y_val, preds, average="macro", zero_division=0))
        if score > best_score:
            best_score = score
            best_alpha = float(alpha)
    return best_alpha


def evaluate_with_prior_adjustment(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    model_name: str,
    num_classes: int = 6,
) -> tuple[float, dict]:
    """Tune Class 0 Bayes prior boost on val, evaluate val/test, and log artifacts."""
    best_alpha = tune_rest_prior_alpha(val_probs, y_val, num_classes=num_classes)

    adj_val_probs = adjust_class0_probs(val_probs, best_alpha)
    adj_test_probs = adjust_class0_probs(test_probs, best_alpha)
    adj_val_preds = np.argmax(adj_val_probs, axis=1)
    adj_test_preds = np.argmax(adj_test_probs, axis=1)

    adj_metrics = {
        "bayes_alpha": float(best_alpha),
        **evaluate_split(
            "val_adj", y_val, adj_val_preds, adj_val_probs, num_classes=num_classes
        ),
        **evaluate_split(
            "test_adj", y_test, adj_test_preds, adj_test_probs, num_classes=num_classes
        ),
    }

    log_evaluation_artifacts(
        "val_adjusted", y_val, adj_val_preds, f"{model_name} (alpha={best_alpha:.2f})", num_classes
    )
    log_evaluation_artifacts(
        "test_adjusted", y_test, adj_test_preds, f"{model_name} (alpha={best_alpha:.2f})", num_classes
    )
    return best_alpha, adj_metrics


def _save_confusion_matrix_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    out_path: Path,
    num_classes: int,
):
    """Render a normalized confusion matrix figure to disk."""
    labels = np.arange(num_classes)
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(labels)
    ax.set_yticks(labels)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def log_evaluation_artifacts(
    split_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    num_classes: int,
):
    """Log classification report and normalized confusion matrix to MLflow."""
    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(num_classes),
        zero_division=0,
        digits=4,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        report_path = tmp_path / f"classification_report_{split_name}.txt"
        report_path.write_text(report, encoding="utf-8")
        mlflow.log_artifact(str(report_path), artifact_path="evaluation")

        cm_path = tmp_path / f"confusion_matrix_{split_name}.png"
        _save_confusion_matrix_plot(
            y_true=y_true,
            y_pred=y_pred,
            title=f"{model_name} - {split_name} normalized confusion matrix",
            out_path=cm_path,
            num_classes=num_classes,
        )
        mlflow.log_artifact(str(cm_path), artifact_path="evaluation")


def log_trained_model(model, X_sample: np.ndarray, y_sample_pred: np.ndarray):
    """Log the trained estimator with an inferred input/output signature."""
    signature = infer_signature(X_sample, y_sample_pred)
    mlflow.sklearn.log_model(
        sk_model=model,
        name="model",
        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        signature=signature,
        input_example=X_sample,
    )
