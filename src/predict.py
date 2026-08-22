import logging
from typing import Optional

import joblib
import pandas as pd

from src.config import MODELS_DIR

logger = logging.getLogger(__name__)

_pipelines: dict = {}


def get_pipeline(model_type: Optional[str] = None):
    """Load (and cache) the pipeline for ``model_type`` (e.g. "XGBoost",
    "CatBoost", "LightGBM"). If ``model_type`` is None, loads the champion
    pipeline (``pipeline.joblib``)."""
    cache_key = model_type or "__champion__"
    if cache_key not in _pipelines:
        filename = f"pipeline_{model_type.lower()}.joblib" if model_type else "pipeline.joblib"
        _pipelines[cache_key] = joblib.load(MODELS_DIR / filename)
    return _pipelines[cache_key]


def predict_batch(df: pd.DataFrame, model_type: Optional[str] = None):
    pipeline = get_pipeline(model_type)
    probabilities = pipeline.predict_proba(df)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    return predictions, probabilities
