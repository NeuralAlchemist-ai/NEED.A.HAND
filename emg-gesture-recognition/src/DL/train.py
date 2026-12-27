import argparse
import random
import shutil
from pathlib import Path

import numpy as np
import mlflow
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from sklearn.metrics import accuracy_score, f1_score

from src.DL.models.MLP import MLP
from src.DL.models.CNN_GRU import EMG_CNN_GRU
from src.DL.models.DWT_ResNet import EMG_DWT_ResNet
from .data_utils import build_dataloaders
from ..ML.baseline.tracking import flatten_dict, setup_mlflow


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def build_model(cfg: dict) -> nn.Module:
    model_cfg = cfg["model"]
    
    models = {
        "MLP": MLP,
        "EMG_CNN_GRU": EMG_CNN_GRU,
        "EMG_DWT_ResNet": EMG_DWT_ResNet,
    }
    if model_cfg["arch"] not in models:
        raise ValueError(f"Unknown model architecture: {model_cfg['arch']}")
    return models[model_cfg["arch"]](model_cfg)

def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class EarlyStopping:
    """Stops training when monitored metric stops improving (higher is better for F1)."""
    def __init__(self, patience: int = 8, min_delta: float = 0.001, path: Path = Path("best_model.pt")):
        self.patience = patience
        self.min_delta = min_delta
        self.path = path
        self.counter = 0
        self.best_score = -float("inf")
        self.early_stop = False

    def __call__(self, score: float, model: nn.Module, best_alpha: float = 1.0):
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "best_alpha": best_alpha,
                "best_val_f1": score,
            }, self.path)
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False


@torch.no_grad()
def evaluate(model: nn.Module, loader, criterion: nn.Module, device: torch.device,
             tune_alpha: bool = True, fixed_alpha: float = 1.0,
             alpha_min: float = 1.0, alpha_max: float = 20.0,
             exclude_rest_from_f1: bool = False):
    model.eval()
    total_loss = 0.0
    all_probs = []
    all_labels = []

    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(inputs)
        loss = criterion(logits, labels)
        total_loss += loss.item() * inputs.size(0)

        probs = torch.softmax(logits, dim=1)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    probs = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_labels, axis=0)
    metric_labels = np.arange(1, probs.shape[1]) if exclude_rest_from_f1 else None

    raw_preds = np.argmax(probs, axis=1)
    raw_f1 = f1_score(y_true, raw_preds, labels=metric_labels, average="macro")
    raw_rest_f1 = f1_score(y_true == 0, raw_preds == 0, zero_division=0)

    if tune_alpha:
        best_alpha = 1.0
        best_f1 = raw_f1
        best_preds = raw_preds
        for alpha in np.linspace(alpha_min, alpha_max, 77):
            adj_probs = probs.copy()
            adj_probs[:, 0] *= alpha
            preds = np.argmax(adj_probs, axis=1)
            score = f1_score(y_true, preds, labels=metric_labels, average="macro")
            if score > best_f1:
                best_f1 = score
                best_alpha = float(alpha)
                best_preds = preds
    else:
        best_alpha = fixed_alpha
        adj_probs = probs.copy()
        adj_probs[:, 0] *= fixed_alpha
        best_preds = np.argmax(adj_probs, axis=1)
        best_f1 = f1_score(y_true, best_preds, labels=metric_labels, average="macro")

    return {
        "loss": avg_loss,
        "raw_f1": raw_f1,
        "cal_f1": best_f1,
        "raw_rest_f1": raw_rest_f1,
        "cal_rest_f1": f1_score(y_true == 0, best_preds == 0, zero_division=0),
        "acc": accuracy_score(y_true, best_preds),
        "alpha": best_alpha,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the EMG CNN-GRU model.")
    parser.add_argument(
        "--config",
        type=str,
        default="src/configs/deep_learning/emg_cnn_gru.yaml",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Override data.data_dir from the config.",
    )
    parser.add_argument(
        "--loso-subject",
        type=int,
        default=None,
        help="Train one leave-subject-out fold, holding out this subject ID.",
    )
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.data_dir is not None:
        cfg["data"]["data_dir"] = args.data_dir
    if args.num_workers is not None:
        cfg["data"]["num_workers"] = args.num_workers
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
        cfg["training"]["warmup_epochs"] = min(
            int(cfg["training"].get("warmup_epochs", 0)), max(0, args.epochs - 1)
        )
    if args.loso_subject is not None:
        cfg["experiment_name"] = f"{cfg['experiment_name']}_loso"
    train_cfg = cfg["training"]
    set_seed(train_cfg.get("seed", 42))

    tracking_uri = cfg.get("tracking_uri", "sqlite:///../mlflow.db")
    setup_mlflow(tracking_uri, cfg["experiment_name"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    run_dir_suffix = (
        f"_subject_{args.loso_subject:02d}"
        + (f"_epochs_{args.epochs}" if args.epochs is not None else "")
        if args.loso_subject is not None
        else ""
    )
    run_dir = Path(cfg.get("run_dir", "runs")) / f"{cfg['experiment_name']}{run_dir_suffix}"
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, run_dir / "config_used.yaml")

    model = build_model(cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded {cfg['model']['arch']} | Parameters: {total_params:,}")

    train_loader, val_loader, test_loader = build_dataloaders(
        cfg, held_out_subject=args.loso_subject
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=train_cfg.get("label_smoothing", 0.05))
    optimizer = optim.AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg.get("weight_decay", 1e-2)
    )

    warmup_epochs = int(train_cfg.get("warmup_epochs", 3))
    total_epochs = int(train_cfg["epochs"])
    if total_epochs < 1 or not 0 <= warmup_epochs < total_epochs:
        raise ValueError("training.epochs must be positive and warmup_epochs in [0, epochs).")

    cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, total_epochs - warmup_epochs),
        eta_min=train_cfg.get("min_lr", 1e-5),
    )
    if warmup_epochs:
        warmup_scheduler = optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
        )
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_epochs],
        )
    else:
        scheduler = cosine_scheduler

    best_ckpt_path = run_dir / "best_model.pt"
    early_stopping = EarlyStopping(
        patience=train_cfg.get("early_stopping_patience", 8),
        min_delta=train_cfg.get("early_stopping_min_delta", train_cfg.get("min_delta", 0.001)),
        path=best_ckpt_path
    )

    tune_prior = cfg.get("inference", {}).get("tune_rest_prior", True)

    mlflow_run_name = (
        f"{cfg['experiment_name']}_subject_{args.loso_subject:02d}"
        + (f"_epochs_{args.epochs}" if args.epochs is not None else "")
        if args.loso_subject is not None
        else cfg["experiment_name"]
    )
    with mlflow.start_run(run_name=mlflow_run_name):
        mlflow.set_tags(
            {
                "stage": "deep_learning",
                "model_arch": cfg["model"]["arch"],
                "split_method": "leave_one_subject_out" if args.loso_subject is not None else "fixed_repetition_split",
                "f1_metric": "gesture_macro_f1_without_rest" if args.loso_subject is not None else "macro_f1_all_classes",
                **(
                    {"held_out_subject": str(args.loso_subject)}
                    if args.loso_subject is not None
                    else {}
                ),
                **(
                    {"fold_training_budget": "epoch_capped_smoke_run"}
                    if args.loso_subject is not None and args.epochs is not None
                    else {}
                ),
            }
        )
        mlflow.log_params(flatten_dict(cfg))
        mlflow.log_params({"device": str(device), "model_parameters": total_params})
        mlflow.log_artifact(str(Path(args.config)), artifact_path="configs")

        for epoch in range(total_epochs):
            model.train()
            running_loss = 0.0

            for inputs, labels in train_loader:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=train_cfg.get("grad_clip", 1.0))
                optimizer.step()

                running_loss += loss.item() * inputs.size(0)

            scheduler.step()
            train_loss = running_loss / len(train_loader.dataset)

            inference_cfg = cfg.get("inference", {})
            val_metrics = evaluate(
                model,
                val_loader,
                criterion,
                device,
                tune_alpha=tune_prior,
                alpha_min=float(inference_cfg.get("alpha_min", 1.0)),
                alpha_max=float(inference_cfg.get("alpha_max", 20.0)),
                exclude_rest_from_f1=args.loso_subject is not None,
            )
            saved = early_stopping(val_metrics["cal_f1"], model, best_alpha=val_metrics["alpha"])

            current_lr = optimizer.param_groups[0]["lr"]
            mlflow.log_metrics(
                {
                    "train_loss": float(train_loss),
                    "val_loss": float(val_metrics["loss"]),
                    "val_raw_f1_macro": float(val_metrics["raw_f1"]),
                    "val_calibrated_f1_macro": float(val_metrics["cal_f1"]),
                    "val_rest_f1_raw": float(val_metrics["raw_rest_f1"]),
                    "val_rest_f1_calibrated": float(val_metrics["cal_rest_f1"]),
                    "val_rest_alpha": float(val_metrics["alpha"]),
                    "learning_rate": float(current_lr),
                },
                step=epoch + 1,
            )

            mark = " *" if saved else ""
            print(
                f"Epoch {epoch+1:02d}/{total_epochs:02d} | LR: {current_lr:.6f} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f} | "
                f"Val Raw F1: {val_metrics['raw_f1']:.4f} | Val Cal F1: {val_metrics['cal_f1']:.4f} "
                f"(alpha={val_metrics['alpha']:.2f}){mark}"
            )

            if early_stopping.early_stop:
                print(f"Early stopping triggered at epoch {epoch+1}. Best Val Cal F1: {early_stopping.best_score:.4f}")
                break

        if not best_ckpt_path.is_file():
            raise RuntimeError("Training ended without saving a best checkpoint.")
        ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        test_metrics = evaluate(
            model,
            test_loader,
            criterion,
            device,
            tune_alpha=False,
            fixed_alpha=ckpt["best_alpha"],
            exclude_rest_from_f1=args.loso_subject is not None,
        )
        mlflow.log_metrics(
            {
                "test_accuracy": float(test_metrics["acc"]),
                "test_raw_f1_macro": float(test_metrics["raw_f1"]),
                "test_calibrated_f1_macro": float(test_metrics["cal_f1"]),
                "test_rest_f1_raw": float(test_metrics["raw_rest_f1"]),
                "test_rest_f1_calibrated": float(test_metrics["cal_rest_f1"]),
                "best_val_calibrated_f1_macro": float(ckpt["best_val_f1"]),
                "best_rest_alpha": float(ckpt["best_alpha"]),
            }
        )
        mlflow.log_artifact(str(best_ckpt_path), artifact_path="checkpoints")
        print("\n=== FINAL TEST RESULTS (Rep 6) ===")
        print(f"Test Accuracy:  {test_metrics['acc']:.4f}")
        f1_label = "Gesture macro F1 (Rest excluded)" if args.loso_subject is not None else "Macro F1"
        print(f"Test Raw {f1_label}: {test_metrics['raw_f1']:.4f}")
        print(f"Test Cal {f1_label}: {test_metrics['cal_f1']:.4f} (using Val alpha={ckpt['best_alpha']:.2f})")
        print(
            f"Test Rest F1:   {test_metrics['raw_rest_f1']:.4f} -> "
            f"{test_metrics['cal_rest_f1']:.4f}"
        )
