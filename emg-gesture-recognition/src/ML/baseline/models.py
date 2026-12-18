from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import lightgbm as lgb
from catboost import CatBoostClassifier
from xgboost import XGBClassifier

def _build_random_forest(params: dict):
    return RandomForestClassifier(**params)


def _build_lda(params: dict):
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LinearDiscriminantAnalysis(**params)),
        ]
    )


def _build_svm(params: dict):
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", SVC(**params)),
        ]
    )


def _build_xgboost(params: dict):

    return XGBClassifier(**params)

def _build_lightgbm(params: dict):

    return lgb.LGBMClassifier(**params)

def _build_catboost(params: dict):

    return CatBoostClassifier(**params)

MODEL_BUILDERS = {
    "random_forest": _build_random_forest,
    "lda": _build_lda,
    "svm": _build_svm,
    "xgboost": _build_xgboost,
    "lightgbm": _build_lightgbm,
    "catboost": _build_catboost,
}


def get_model(model_cfg: dict):
    """Instantiate a configured baseline estimator by name."""
    name = model_cfg["name"].lower()
    params = model_cfg.get("params") or {}

    if name not in MODEL_BUILDERS:
        supported = ", ".join(sorted(MODEL_BUILDERS))
        raise ValueError(f"Model '{name}' not supported. Supported: {supported}")

    return MODEL_BUILDERS[name](params)
