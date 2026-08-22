import json
import logging
import math
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.db import Base, SessionLocal, engine, get_db
from app.models import Prediction
from app.schemas import LoanApplication, PredictionResponse, BatchPredictionRequest
from src.config import CATEGORICAL_FEATURES, MODELS_DIR, NUMERIC_FEATURES
from src.predict import predict_batch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Shared state
# _models maps model_type (e.g. "XGBoost") -> {pipeline, classifier, preprocessor,
# feature_names, explainer}. Populated at startup with every model trained by
# src.train, so the API/dashboard can offer a model-selection dropdown.
_models: dict = {}
_champion_type: Optional[str] = None
_model_version = "1.0.0"


def _model_display_name(model_type: str) -> str:
    return f"CreditRisk{model_type}"


def _resolve_model(model_type: Optional[str]) -> dict:
    key = model_type or _champion_type
    if key not in _models:
        available = ", ".join(_models.keys())
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model_type '{model_type}'. Available: {available}",
        )
    return _models[key]

# In-memory tracking of background batch-save jobs: job_id -> {total, saved, status, updated_at}
_batch_jobs: dict = {}
_BATCH_SAVE_CHUNK = 100
_BATCH_JOB_TTL_SECONDS = 3600  # evict finished/stale jobs after 1 hour


def _cleanup_stale_batch_jobs():
    cutoff = time.time() - _BATCH_JOB_TTL_SECONDS
    stale_ids = [jid for jid, job in _batch_jobs.items() if job.get("updated_at", 0) < cutoff]
    for jid in stale_ids:
        _batch_jobs.pop(jid, None)


def _to_finite(value: float, default: float = 0.0) -> float:
    return float(value) if math.isfinite(float(value)) else default


def _risk_recommendation(probability: float):
    probability = _to_finite(probability)
    if probability < 0.30:
        return "LOW", "APPROVE"
    if probability < 0.60:
        return "MEDIUM", "REVIEW"
    return "HIGH", "REJECT"


def _build_explanation(model_bundle: dict, preprocessed_row):
    """Return top drivers as a list of dicts. Falls back to global feature importances if SHAP fails."""
    explainer = model_bundle["explainer"]
    feature_names = model_bundle["feature_names"]
    classifier = model_bundle["classifier"]
    try:
        if explainer is not None:
            shap_values = explainer.shap_values(preprocessed_row)
            # XGBoost binary sometimes returns a list per class
            if isinstance(shap_values, list):
                values = shap_values[1][0]
            else:
                values = shap_values[0]
            pairs = list(zip(feature_names, values))
            pairs.sort(key=lambda x: abs(float(x[1])) if math.isfinite(float(x[1])) else 0.0, reverse=True)
            return [
                {
                    "feature": name,
                    "shap_value": _to_finite(value),
                    "contribution": "increases_risk" if _to_finite(value, 0.0) > 0 else "decreases_risk",
                }
                for name, value in pairs[:5]
            ]
    except Exception as e:
        logger.warning("SHAP explanation failed: %s", e)

    # Fallback: global feature importances
    importances = classifier.feature_importances_
    pairs = list(zip(feature_names, importances))
    pairs.sort(key=lambda x: x[1], reverse=True)
    return [
        {
            "feature": name,
            "importance": _to_finite(value),
            "contribution": "global_driver",
        }
        for name, value in pairs[:5]
    ]


def _predict_one(app: LoanApplication, model_type: Optional[str] = None) -> dict:
    model_bundle = _resolve_model(model_type)
    pipeline = model_bundle["pipeline"]
    preprocessor = model_bundle["preprocessor"]

    df = pd.DataFrame([app.model_dump()])
    # Turn explicit Nones / NaNs into proper numpy NaNs so the fitted
    # SimpleImputers (median for numeric, most_frequent for categorical) run.
    df = df.where(pd.notna(df), np.nan)
    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce")
    raw_prob = float(pipeline.predict_proba(df)[0, 1])
    probability = _to_finite(raw_prob)
    prediction = int(probability >= 0.5)
    risk, recommendation = _risk_recommendation(probability)

    # Run the same cleaning/imputation/feature-engineering steps the pipeline
    # uses internally (everything before "preprocessor"/"classifier") so the
    # preprocessor sees the extended (raw + engineered) feature set it was fit on.
    engineered_df = df
    for _, step in pipeline.steps[:-2]:
        engineered_df = step.transform(engineered_df)
    preprocessed = preprocessor.transform(engineered_df)
    explanation = _build_explanation(model_bundle, preprocessed)
    return {
        **app.model_dump(),
        "probability": probability,
        "prediction": prediction,
        "risk_level": risk,
        "recommendation": recommendation,
        "explanation": explanation,
        "model_type": model_bundle["model_type"],
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _models, _champion_type, _model_version
    _model_version = os.getenv("MODEL_VERSION", "1.0.0")

    # The training pipeline picks a "champion" among XGBoost/CatBoost/LightGBM
    # and records which one won (plus every model_type it trained) in
    # champion_info.json - reflect that here instead of hardcoding one model.
    champion_info_path = MODELS_DIR / "champion_info.json"
    if not champion_info_path.exists():
        raise RuntimeError(f"{champion_info_path} not found. Run training first.")
    champion_info = json.loads(champion_info_path.read_text())
    _champion_type = champion_info.get("model_type")
    available_types = champion_info.get("available_models") or [_champion_type]

    import shap

    for model_type in available_types:
        per_model_path = MODELS_DIR / f"pipeline_{model_type.lower()}.joblib"
        # The champion is also saved as the generic pipeline.joblib; fall back
        # to that if a per-model file isn't present for some reason.
        model_path = per_model_path if per_model_path.exists() else MODELS_DIR / "pipeline.joblib"
        if not model_path.exists():
            logger.warning("Model artifact for %s not found at %s; skipping.", model_type, model_path)
            continue
        logger.info("Loading %s model from %s", model_type, model_path)
        model_pipeline = joblib.load(model_path)
        model_preprocessor = model_pipeline.named_steps["preprocessor"]
        model_classifier = model_pipeline.named_steps["classifier"]
        model_feature_names = list(model_preprocessor.get_feature_names_out())

        # shap.TreeExplainer accepts the fitted sklearn-style classifier directly
        # and works generically across XGBoost, LightGBM and CatBoost.
        try:
            model_explainer = shap.TreeExplainer(model_classifier)
        except Exception as e:
            logger.warning("SHAP not available for %s: %s", model_type, e)
            model_explainer = None

        _models[model_type] = {
            "model_type": model_type,
            "pipeline": model_pipeline,
            "preprocessor": model_preprocessor,
            "classifier": model_classifier,
            "feature_names": model_feature_names,
            "explainer": model_explainer,
        }
        logger.info("%s ready (champion=%s)", model_type, model_type == _champion_type)

    if _champion_type not in _models:
        raise RuntimeError(f"Champion model '{_champion_type}' could not be loaded.")

    # Ensure tables exist
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title="Credit Risk Decisioning API",
    description="Production-style credit risk prediction API, serving the best of XGBoost/CatBoost/LightGBM selected during training.",
    version=_model_version,
    lifespan=lifespan,
)


@app.get("/health")
def health(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {e}")
    return {
        "status": "ok",
        "model": _model_display_name(_champion_type),
        "model_version": _model_version,
        "champion_model_type": _champion_type,
        "available_model_types": list(_models.keys()),
        "probability_thresholds": {"low": 0.30, "medium": 0.60, "high": 1.0},
    }


@app.get("/models")
def list_models():
    """List every trained model_type available for inference selection (e.g. for a
    frontend dropdown), along with its validation metrics and champion status."""
    comparison_path = MODELS_DIR / "model_comparison.json"
    comparison = json.loads(comparison_path.read_text()) if comparison_path.exists() else {}
    return {
        "champion": _champion_type,
        "models": [
            {
                "model_type": model_type,
                "display_name": _model_display_name(model_type),
                "is_champion": model_type == _champion_type,
                "metrics": comparison.get(model_type, {}),
            }
            for model_type in _models.keys()
        ],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(
    app_data: LoanApplication,
    db: Session = Depends(get_db),
    model_type: Optional[str] = Query(default=None, description="XGBoost, CatBoost, or LightGBM. Defaults to the champion model."),
):
    result = _predict_one(app_data, model_type=model_type)
    model_name = _model_display_name(result["model_type"])
    record = Prediction(
        input_data=app_data.model_dump(),
        probability=result["probability"],
        risk_level=result["risk_level"],
        recommendation=result["recommendation"],
        explanation=result["explanation"],
        model_name=model_name,
        model_version=_model_version,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return PredictionResponse(
        id=record.id,
        created_at=record.created_at,
        **{k: v for k, v in result.items() if k != "model_type"},
        model_name=record.model_name,
        model_version=record.model_version,
    )


def _save_batch_background(job_id: str, applications: list, results: list, model_name: str):
    db = SessionLocal()
    try:
        total = len(results)
        for start in range(0, total, _BATCH_SAVE_CHUNK):
            chunk_apps = applications[start:start + _BATCH_SAVE_CHUNK]
            chunk_results = results[start:start + _BATCH_SAVE_CHUNK]
            records = [
                Prediction(
                    input_data=app.model_dump(),
                    probability=res["probability"],
                    risk_level=res["risk_level"],
                    recommendation=res["recommendation"],
                    explanation=[],
                    model_name=model_name,
                    model_version=_model_version,
                )
                for app, res in zip(chunk_apps, chunk_results)
            ]
            db.add_all(records)
            db.commit()
            _batch_jobs[job_id]["saved"] = min(start + _BATCH_SAVE_CHUNK, total)
            _batch_jobs[job_id]["updated_at"] = time.time()
        _batch_jobs[job_id]["status"] = "done"
        _batch_jobs[job_id]["updated_at"] = time.time()
    except Exception as e:
        logger.exception("Batch save job %s failed: %s", job_id, e)
        _batch_jobs[job_id]["status"] = "error"
        _batch_jobs[job_id]["error"] = str(e)
        _batch_jobs[job_id]["updated_at"] = time.time()
    finally:
        db.close()


@app.post("/batch-predict")
def batch_predict(
    payload: BatchPredictionRequest,
    background_tasks: BackgroundTasks,
    model_type: Optional[str] = Query(default=None, description="XGBoost, CatBoost, or LightGBM. Defaults to the champion model."),
):
    model_bundle = _resolve_model(model_type)
    model_name = _model_display_name(model_bundle["model_type"])

    applications = payload.applications
    df = pd.DataFrame([app.model_dump() for app in applications])
    df = df.where(pd.notna(df), np.nan)
    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce")
    raw_preds, raw_probs = predict_batch(df, model_type=model_bundle["model_type"])

    results = []
    for app, prob in zip(applications, raw_probs):
        probability = _to_finite(float(prob))
        risk, recommendation = _risk_recommendation(probability)
        results.append(PredictionResponse(
            **app.model_dump(),
            probability=probability,
            risk_level=risk,
            recommendation=recommendation,
            explanation=[],
            model_name=model_name,
            model_version=_model_version,
        ))

    result_dicts = [r.model_dump() for r in results]

    _cleanup_stale_batch_jobs()
    job_id = str(uuid.uuid4())
    _batch_jobs[job_id] = {"total": len(results), "saved": 0, "status": "running", "updated_at": time.time()}
    background_tasks.add_task(_save_batch_background, job_id, applications, result_dicts, model_name)

    return {"predicted": len(results), "results": result_dicts, "job_id": job_id}


@app.get("/batch-save-progress/{job_id}")
def batch_save_progress(job_id: str):
    job = _batch_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/predictions")
def get_predictions(limit: int = 50, offset: int = 0, db: Session = Depends(get_db)):
    records = db.query(Prediction).order_by(Prediction.created_at.desc()).offset(offset).limit(limit).all()
    return records


@app.get("/predictions/{prediction_id}")
def get_prediction(prediction_id: int, db: Session = Depends(get_db)):
    record = db.query(Prediction).filter(Prediction.id == prediction_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Prediction not found")
    return record


@app.get("/model-info")
def model_info():
    metrics_path = MODELS_DIR / "metrics.json"
    metrics = {}
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
    return {
        "model_name": _model_display_name(_champion_type),
        "model_version": _model_version,
        "features": {
            "numeric": [
                "person_age",
                "person_income",
                "person_emp_length",
                "loan_amnt",
                "loan_int_rate",
                "loan_percent_income",
                "cb_person_cred_hist_length",
            ],
            "categorical": [
                "person_home_ownership",
                "loan_intent",
                "loan_grade",
                "cb_person_default_on_file",
            ],
        },
        "metrics": metrics,
    }
