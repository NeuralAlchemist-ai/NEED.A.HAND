# EMG Gesture Recognition

Surface EMG gesture classification using the NinaPro DB2 dataset. This project contains preprocessing pipelines, feature-based machine-learning baselines, PyTorch models, and MLflow tracking.

The checked-out dataset contains **20 subjects** with E1 and E2 recordings (40 recordings total). NinaPro DB2 itself includes 40 subjects; this repository’s results use the 20 subjects currently available here.

## Task and labels

Selected NinaPro stimulus IDs are mapped into eight project classes. Source IDs are exercise-specific, so E1 and E2 stimuli can map to the same target class.

| Target ID | Target class | NinaPro source |
|---:|---|---|
| 0 | Rest | E1/E2: 0 |
| 1 | Hand Open | E1: 5 |
| 2 | Power Fist | E1: 6; E2: 18 |
| 3 | Tripod Pinch | E2: 23 |
| 4 | Lateral / Key Grip | E2: 31 |
| 5 | Index Point | E1: 7 |
| 6 | Wrist Flexion | E1: 13 |
| 7 | Wrist Extension | E1: 14 |

The mapping is defined in [`src/configs/data.yaml`](src/configs/data.yaml). Other NinaPro movements are excluded from this eight-class task.

## Repository layout

```text
data/
├── raw/DB2_s1..DB2_s20/              # NinaPro .mat recordings
├── processed/DB2_all_8class/         # 30-feature splits, labels, subject IDs
└── windows/                          # Six-channel signal windows, labels, subject IDs
src/
├── configs/
│   ├── data.yaml                     # Dataset and preprocessing settings
│   ├── baseline/                     # Random Forest, XGBoost, LDA, LightGBM, CatBoost
│   ├── tuned/                        # XGBoost/CatBoost search spaces and configs
│   └── deep_learning/                # MLP, CNN-GRU and DWT-ResNet configs
├── ML/                               # Feature-based training, tuning and LOSO
├── DL/                               # PyTorch models, training and LOSO
└── preprocess_pipiline.py            # Shared filtering, windowing and features
../mlflow.db                          # Combined MLflow tracking database
../mlartifacts/                       # Local MLflow artifacts
```

## Preprocessing

Run the pipeline from this project directory:

```bash
uv run --project .. python -m src.preprocess_pipiline
```

The pipeline processes the available E1/E2 recordings in this order:

1. Selects six EMG channels: `[0, 1, 3, 4, 5, 7]`.
2. Applies an order-4 Butterworth bandpass from 20–450 Hz before normalization.
3. Z-score normalizes each recording using per-channel statistics from repetitions 0–4.
4. Creates 200 ms windows (400 samples at 2 kHz) at a 50 ms stride. Each accepted window contains one repetition and one label.
5. Maps source labels to the target classes listed above.
6. Uses repetitions 0–4 for training, 5 for validation, and 6 for testing in the standard split.
7. Downsamples training Rest windows to 3.0 times the mean active-class count. Validation and test keep their natural distributions. Wrist rejection is disabled.

The standard split has these sizes:

| Split | Windows | Rest windows | Feature shape |
|---|---:|---:|---|
| Train, balanced | 80,170 | 24,051 | `(80170, 30)` |
| Validation | 72,767 | 58,981 | `(72767, 30)` |
| Test | 73,335 | 59,273 | `(73335, 30)` |

Each feature row contains MAV, RMS, waveform length (WL), zero crossings (ZC), and slope sign changes (SSC) for each of the six channels. With `save_windows: true`, the pipeline also writes signal windows shaped `(N, 6, 400)` for the sequence models. Subject-ID files align with both feature and window splits and are used by LOSO.

## Evaluation protocols

### Standard repetition split

Train, validation, and test include windows from the same subjects, separated by repetition. This measures performance on held-out repetitions from familiar subjects; it is **not** a cross-subject evaluation.

### Leave-one-subject-out (LOSO)

Each of the 20 subjects is held out once. A fold trains on repetitions 0–4 from the other 19 subjects, validates on their repetition 5, and tests on the held-out subject’s repetition 6. The reported gesture macro F1 excludes Rest; Rest F1 is reported separately. Rest-prior adjustment is selected using validation data only.

**Normalization caveat:** the existing preprocessing z-scores each recording using that subject’s repetitions 0–4. A held-out subject is excluded from model fitting and tuning, but their unlabeled repetitions 0–4 contribute to normalization calibration. These LOSO results therefore include per-subject unsupervised calibration; they do not represent a strict zero-calibration evaluation.

## Results

Results below were read from the combined MLflow database. Scores are rounded to four decimals.

### Standard repetition split

Macro F1 here includes all eight classes. Adjusted scores apply a Rest probability multiplier selected on validation data.

| Model | Test accuracy | Raw macro F1 | Rest-adjusted macro F1 |
|---|---:|---:|---:|
| Random Forest | 0.7991 | 0.5850 | **0.6471** |
| XGBoost | 0.8283 | 0.5802 | 0.6098 |
| LDA | 0.7644 | 0.3929 | 0.4022 |
| LightGBM | 0.8285 | 0.5940 | 0.6274 |
| CatBoost | 0.8291 | 0.5659 | 0.5926 |
| XGBoost tuned | 0.8386 | 0.6075 | 0.6385 |
| CatBoost tuned | 0.8363 | 0.6133 | **0.6496** |

The standard-split DL runs report macro F1 across all eight classes:

| Model | Test accuracy | Raw macro F1 | Rest-adjusted macro F1 |
|---|---:|---:|---:|
| CNN-GRU | 0.8701 | 0.5241 | 0.5707 |
| DWT-ResNet | 0.8802 | 0.5877 | 0.6238 |
| MLP | **0.8902** | 0.5880 | **0.6492** |

### LOSO: feature-based ML

The table gives the mean of the per-subject scores across all 20 folds. Gesture macro F1 excludes Rest.

| Model | Gesture F1, raw | Gesture F1, adjusted | Rest F1, raw | Rest F1, adjusted |
|---|---:|---:|---:|---:|
| Random Forest | 0.2887 | 0.2988 | 0.8226 | 0.9311 |
| XGBoost baseline | 0.2913 | 0.3078 | 0.8491 | 0.9247 |
| LDA | 0.3002 | 0.3009 | 0.8162 | 0.8917 |
| LightGBM | 0.2803 | 0.2969 | 0.8594 | 0.9276 |
| CatBoost baseline | 0.3088 | 0.3150 | 0.8390 | 0.9119 |
| XGBoost tuned | 0.3084 | 0.3185 | 0.8595 | 0.9306 |
| CatBoost tuned | **0.3241** | **0.3316** | **0.8699** | 0.9227 |

The LOSO tuning runs used two Optuna trials per fold, with tree count capped at 200 and depth at 6. The tuning objective was validation gesture macro F1 excluding Rest.

### LOSO: DL window models

These are means and standard deviations across 20 held-out subjects. Gesture macro F1 excludes Rest; Rest F1 is shown separately.

| Model | Gesture F1, raw | Gesture F1, adjusted | Rest F1, raw | Rest F1, adjusted |
|---|---:|---:|---:|---:|
| CNN-GRU | 0.2987 ± 0.0929 | 0.3231 ± 0.1102 | 0.7958 ± 0.2020 | 0.9108 ± 0.0817 |
| DWT-ResNet | 0.3232 ± 0.1036 | **0.3459 ± 0.1234** | 0.8600 ± 0.1485 | **0.9224 ± 0.0581** |

## Training

Run commands from `emg-gesture-recognition/`. Install the project dependencies from the parent directory:

```bash
uv sync --project ..
```

Train the default standard-split ML baselines and tune the configured XGBoost/CatBoost models:

```bash
uv run --project .. python -m src.ML.baseline.train
uv run --project .. python -m src.ML.tuned.tune_model
```

Run the feature-based ML LOSO baseline and tuning suite:

```bash
uv run --project .. python -m src.ML.loso --n-trials 2
```

Train a standard-split DL model or run all LOSO folds for a selected DL config:

```bash
uv run --project .. python -m src.DL.train \
  --config src/configs/deep_learning/emg_cnn_gru.yaml

uv run --project .. python -m src.DL.loso \
  --config src/configs/deep_learning/emg_cnn_gru.yaml \
  --data-dir data/windows
```

The LOSO launcher discovers subject IDs from `subject_test.npy` and trains one model per held-out subject. `--subjects 1 2` runs selected folds only; it is useful for a smoke run but does not produce a complete LOSO result. `--num-workers` and `--epochs` can override the corresponding training settings.

For MLP, use `src/configs/deep_learning/mlp.yaml` and the feature directory (`data/processed/DB2_all_8class`) instead of `data/windows`.

## MLflow

The canonical tracking database is `../mlflow.db` when commands run from this directory. It contains the existing feature ML/DL runs and 40 imported DL LOSO runs: 20 CNN-GRU and 20 DWT-ResNet. Three runs from the separate `src/DL/mlflow.db` were identical to runs already in the canonical database and were deduplicated. The empty project-level database was skipped.

The downloaded LOSO SQLite database did not include its Kaggle artifact directories. Its metrics, parameters, tags, and metric histories are in the merged database; model checkpoints and CSV artifacts from those runs are not available locally.

Open the tracking UI with:

```bash
uv run --project .. mlflow ui --backend-store-uri sqlite:///../mlflow.db
```
