# EMG Gesture Recognition (ML Pipeline)

Surface EMG gesture classification pipeline for prosthetic hand control built on **NinaPro DB2** (20 subjects, `E1` + `E2` recordings, 40 `.mat` files).

---

## 1. Target Prosthetic Classes

Raw NinaPro DB2 stimulus IDs are mapped into **6 prosthetic actions** in [`src/configs/data.yaml`](src/configs/data.yaml):

| Class | Prosthetic Action | NinaPro DB2 Source |
| :---: | :--- | :--- |
| `0` | **Rest** (Neutral / Hold) | `E1 / E2 -> 0` (+ `25%` of `E1 -> 13, 14` wrist flexion/extension in training) |
| `1` | **Hand Open** | `E1 -> 5` |
| `2` | **Power Grasp / Fist** | `E1 -> 6`, `E2 -> 18` |
| `3` | **Precision Pinch** | `E2 -> 20, 23` |
| `4` | **Lateral / Key Grip** | `E2 -> 31` |
| `5` | **Index Point** | `E1 -> 7` |

---

## 2. Project Structure

```text
emg-gesture-recognition/
├── data/
│   ├── raw/DB2_s1..DB2_s20/           # Raw NinaPro DB2 .mat recordings
│   └── processed/DB2_all_6class/      # Saved .npy splits & metadata.json
├── src/
│   ├── configs/
│   │   ├── data.yaml                  # Dataset, preprocessing, mapping & balancing config
│   │   ├── baseline/                  # random_forest, xgboost, lightgbm, catboost, lda, svm
│   │   └── tuned/                     # Optuna TPE search spaces & *_best.yaml outputs
│   ├── ML/
│   │   ├── baseline/
│   │   │   ├── models.py              # Model factory (RF, XGB, LGBM, CatBoost, LDA, SVM)
│   │   │   ├── tracking.py            # MLflow logging, plots & Bayes prior adjustment
│   │   │   └── train.py               # Train/evaluate models from saved .npy splits
│   │   └── tuned/
│   │       └── tune_model.py          # Optuna TPE hyperparameter tuning
│   └── preprocess_pipiline.py         # Multi-subject preprocessing & feature extraction
├── mlflow.db                          # Local SQLite MLflow tracking store
└── mlartifacts/                       # Saved MLflow models, configs & evaluation plots
```

---

## 3. Preprocessing & Feature Engineering

[`src/preprocess_pipiline.py`](src/preprocess_pipiline.py) processes all 40 recordings and saves reusable splits to `data/processed/DB2_all_6class/` as six uncompressed NumPy files: `X_train.npy`, `y_train.npy`, `X_val.npy`, `y_val.npy`, `X_test.npy`, and `y_test.npy`. Load them with NumPy alone; for PyTorch, `torch.from_numpy(np.load("X_train.npy"))` can be passed directly to a `TensorDataset`.

With `save_windows: true` in `src/configs/data.yaml`, the matching raw `(N, 6, 400)` float32 window tensors and labels are saved as the same six `.npy` filenames under `data/windows/`. Training windows use the same rest downsampling and wrist rejection selection as the feature splits.

1. **Channel Selection**: 6 forearm channels `[0, 1, 3, 4, 5, 7]` at `2000 Hz`.
2. **Leak-Free Normalization**: Per-recording z-score normalization fit strictly on training repetitions `[0, 1, 2, 3, 4]`.
3. **Windowing**: `200 ms` (`400` samples) windows with `50 ms` (`100` samples) stride, keeping single-repetition, pure-label windows.
4. **Time-Domain Features** (`6 × 5 = 30` features per window): `MAV`, `RMS`, `WL`, `ZC`, `SSC` (threshold `0.1`).
5. **Repetition-Based Split**:
   - **Train**: repetitions `0–4` (`64,128` windows)
   - **Val**: repetition `5` (`72,114` windows)
   - **Test**: repetition `6` (`72,716` windows)
6. **Training-Only Balancing**:
   - **Rest Downsampling**: randomly undersamples natural Class `0` (`254,491` → `8,107`) so total training Class `0` matches the mean count of active classes `1–5` (`10,688`).
   - **Wrist Rejection**: includes `2,581` training windows from `E1` wrist flexion/extension (`13, 14`) labeled as Class `0` to suppress false triggers during wrist motion.

---

## 4. Training, Tuning & Prior Adjustment

- **Config-Driven Training**: [`src/ML/baseline/train.py`](src/ML/baseline/train.py) reads the saved `.npy` feature splits directly without rerunning preprocessing.
- **Hyperparameter Tuning (Optuna TPE)**: [`src/ML/tuned/tune_model.py`](src/ML/tuned/tune_model.py) optimizes `val_f1_macro` using `TPESampler` on `train`/`val` only and exports `xgboost_best.yaml` and `catboost_best.yaml`.
- **Bayes' Rule Prior Adjustment**: Because Class `0` is undersampled during training (`~16.7%`) compared to real/validation distributions (`~81.8%`), [`tracking.py`](src/ML/baseline/tracking.py) tunes a Class `0` probability multiplier $\alpha$ on `X_val` and renormalizes predicted probabilities before `argmax`:
  $$P_{\text{adjusted}}(y=c \mid x) \propto P_{\text{model}}(y=c \mid x) \times \frac{P_{\text{real}}(y=c)}{P_{\text{train}}(y=c)}$$

---

## 5. Usage

Run all commands from `emg-gesture-recognition/`:

```bash
# 1. Install dependencies from the repository root project
uv sync --project ..

# 2. Preprocess all 20 subjects and save .npy splits
uv run --project .. python src/preprocess_pipiline.py

# 3. Train baseline models
uv run --project .. python src/ML/baseline/train.py

# Or run specific configs (including tuned best configs)
uv run --project .. python src/ML/baseline/train.py \
  --configs src/configs/baseline/random_forest.yaml src/configs/tuned/xgboost_best.yaml src/configs/tuned/catboost_best.yaml

# 4. Run Optuna TPE hyperparameter tuning (XGBoost & CatBoost)
uv run --project .. python src/ML/tuned/tune_model.py

# 5. Launch MLflow UI
uv run --project .. mlflow ui --backend-store-uri sqlite:///mlflow.db

# 6. Train the deep learning model
uv run --project .. python -m src.DL.train
```

---

## 6. Results (`DB2_all_6class`, Test Set)

| Model | $\alpha$ (tuned on `X_val`) | Test Acc (Raw → Adjusted) | Test Macro F1 (Raw → Adjusted) |
| :--- | :---: | :---: | :---: |
| `random_forest` | `3.48` | `0.7312` → **`0.8713`** | `0.5341` → **`0.6359`** |
| `lightgbm` | `6.78` | `0.6973` → **`0.8685`** | `0.5030` → **`0.6209`** |
| `xgboost` (TPE tuned) | `11.17` | `0.7311` → **`0.8724`** | `0.5331` → **`0.6326`** |
| `catboost` (TPE tuned) | `16.47` | `0.7357` → **`0.8776`** | `0.5390` → **`0.6305`** |
