import logging
import joblib
import pandas as pd
from src.config import MODELS_DIR

logger = logging.getLogger(__name__)

_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = joblib.load(MODELS_DIR / "pipeline.joblib")
    return _pipeline


def predict_batch(df: pd.DataFrame):
    pipeline = get_pipeline()
    probabilities = pipeline.predict_proba(df)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    return predictions, probabilities
