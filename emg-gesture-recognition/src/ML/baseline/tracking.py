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
