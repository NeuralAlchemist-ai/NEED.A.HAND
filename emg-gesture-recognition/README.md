# EMG Gesture Recognition

Surface EMG gesture classification for prosthetic-hand control using the NinaPro DB2 recordings available in this repository. This checkout contains 20 subjects and E1/E2 recordings (40 `.mat` files); DB2 as a full dataset contains 40 subjects.

## Target classes

The current task maps selected NinaPro stimulus IDs into eight project classes. The IDs are exercise-specific, so the same target class can combine recordings from E1 and E2.

| Target ID | Class | NinaPro source |
|---:|---|---|
| 0 | Rest | E1/E2: 0 |
| 1 | Hand Open | E1: 5 |
| 2 | Power Fist | E1: 6; E2: 18 |
| 3 | Tripod Pinch | E2: 23 |
| 4 | Lateral / Key Grip | E2: 31 |
| 5 | Index Point | E1: 7 |
| 6 | Wrist Flexion | E1: 13 |
| 7 | Wrist Extension | E1: 14 |

The mapping is configured in [`src/configs/data.yaml`](src/configs/data.yaml). Other NinaPro movements, including E2 stimulus 20, are currently excluded.

## Repository layout

```text
data/
├── raw/DB2_s1..DB2_s20/              # NinaPro .mat recordings in this checkout
├── processed/DB2_all_8class/         # 30-feature NumPy splits and metadata
└── windows/                          # Six-channel signal window NumPy splits
src/
├── configs/
│   ├── data.yaml                     # Dataset, class mapping and preprocessing
│   ├── baseline/                     # Random Forest, XGBoost, LightGBM, CatBoost, LDA
│   ├── tuned/                        # XGBoost/CatBoost Optuna spaces and best configs
│   └── deep_learning/                # MLP, CNN-GRU and DWT-ResNet configurations
├── DL/                               # PyTorch training, data loading and model definitions
├── ML/                               # Scikit-learn/boosting baselines and tuning
└── preprocess_pipiline.py            # Shared filtering, windowing and feature extraction
mlflow.db                             # Root MLflow tracking database
mlartifacts/                          # MLflow artifacts
```

## Preprocessing and current split

Run [`src/preprocess_pipiline.py`](src/preprocess_pipiline.py) from this project directory. It reads all 40 available E1/E2 recordings and performs these steps:

1. Selects six of the 12 EMG channels: `[0, 1, 3, 4, 5, 7]`.
2. Applies an order-4 Butterworth bandpass from 20 to 450 Hz before normalization.
3. Z-score normalizes each recording using per-channel statistics from repetitions 0–4 only.
4. Makes 200 ms windows (400 samples at 2 kHz) every 50 ms (100 samples), requiring a single repetition and a single label throughout each window.
5. Maps selected source labels to the eight target classes above.
6. Splits by repetition: 0–4 train, 5 validation, and 6 test. All three splits contain windows from the same subjects. **This is not leave-subject-out evaluation.**
7. Downsamples only training Rest windows to `rest_multiplier × mean(active-class count)`. The current multiplier is 3.0. Validation and test keep their natural class distributions. Wrist rejection is disabled.

The latest generated splits contain:

| Split | Windows | Rest windows | Shape of feature `X` |
|---|---:|---:|---|
| Train, after balancing | 80,170 | 24,051 | `(80170, 30)` |
| Validation | 72,767 | 58,981 | `(72767, 30)` |
| Test | 73,335 | 59,273 | `(73335, 30)` |

Each feature row contains five time-domain values per channel: MAV, RMS, waveform length (WL), zero crossings (ZC), and slope sign changes (SSC), for 30 values total. The six `.npy` feature and label files are saved under `data/processed/DB2_all_8class/`.

When `save_windows: true`, the pipeline also writes matching normalized signal windows with shape `(N, 6, 400)` under `data/windows/`. These are used by the sequence DL models. The DL data loader applies signal augmentation only to training windows. For MLP, it loads the 30-feature splits and, when `scale_features: true`, standardizes them using training-set statistics.

## Training and MLflow

Install dependencies from the repository root, then run commands from `emg-gesture-recognition/`:

```bash
uv sync --project ..

# Regenerate the current 8-class feature and window splits
uv run --project .. python -m src.preprocess_pipiline

# Train the default non-SVM baseline suite
uv run --project .. python -m src.ML.baseline.train

# Tune XGBoost and CatBoost (25 and 20 Optuna trials respectively)
uv run --project .. python -m src.ML.tuned.tune_model

# Open the root MLflow database
uv run --project .. mlflow ui --backend-store-uri sqlite:///../mlflow.db
```

The DL model configs and previous DL runs are present, but the current DL training entry point still needs its imports fixed before these configs can be launched: `train.py` imports classes from `src.DL.models`, while `models/__init__.py` exports none, and `models/MLP.py` does not import `torch` or `torch.nn`. After fixing those imports, train a model with, for example, `uv run --project .. python -m src.DL.train --config src/configs/deep_learning/mlp.yaml`.

The current ML baseline configs log to `emg-gesture-recognition-8class-baseline`; tuning configs use `emg-gesture-recognition-8class-tuned`. DL runs are in separate architecture-specific experiments. The DL database’s three runs were merged into the root `mlflow.db`; their params, tags, and metric histories were preserved. Their original artifact paths were on Kaggle and were not available to copy locally.

The baseline models optimize their own training objectives. Optuna selects XGBoost/CatBoost settings using validation macro F1. For probabilistic ML models, the tracking code also searches a Rest probability multiplier on validation data and reports adjusted scores. DL training uses cross-entropy for gradient updates, while checkpoint selection and early stopping use validation calibrated macro F1.

## Recorded test results

These are the current recorded results in MLflow for the repetition-based split described above. `Raw F1` uses model predictions directly; `Adjusted F1` applies the Rest prior multiplier selected on validation.

| Model | Test accuracy, raw | Test macro F1, raw | Test macro F1, adjusted |
|---|---:|---:|---:|
| Random Forest | 0.7991 | 0.5850 | **0.6471** |
| XGBoost baseline | 0.8283 | 0.5802 | 0.6098 |
| LDA | 0.7644 | 0.3929 | 0.4022 |
| LightGBM | 0.8285 | 0.5940 | 0.6274 |
| CatBoost baseline | 0.8291 | 0.5659 | 0.5926 |
| XGBoost tuned | 0.8386 | 0.6075 | 0.6385 |
| CatBoost tuned | 0.8363 | 0.6133 | **0.6496** |

The merged DL runs report these test macro F1 values:

| Model | Raw | Rest-adjusted |
|---|---:|---:|
| CNN-GRU | 0.5241 | 0.5707 |
| DWT-ResNet | 0.5877 | 0.6238 |
| MLP | 0.5880 | 0.6492 |

These scores do not measure performance on unseen subjects. Use a subject-held-out or leave-one-subject-out split to estimate cross-subject generalization.
