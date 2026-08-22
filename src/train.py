import json
import logging
import os
import time
from pathlib import Path

import joblib
import matplotlib
import mlflow
import mlflow.sklearn
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
)
from xgboost import XGBClassifier

from src.config import DATA_PATH, MODELS_DIR, ARTIFACTS_DIR, NUMERIC_FEATURES, CATEGORICAL_FEATURES
from src.pipeline import load_data, build_preprocessor, get_feature_names, prepare_data, build_full_pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Primary metric used to pick the champion model among XGBoost/CatBoost/LightGBM.
CHAMPION_METRIC = "val_roc_auc"


def build_xgb_model(scale_pos_weight: float = 1.0):
    return XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
    )


def build_catboost_model(scale_pos_weight: float = 1.0):
    return CatBoostClassifier(
        iterations=300,
        depth=5,
        learning_rate=0.05,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=42,
        scale_pos_weight=scale_pos_weight,
        verbose=False,
        allow_writing_files=False,
    )


def build_lightgbm_model(scale_pos_weight: float = 1.0):
    return LGBMClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary",
        random_state=42,
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
        verbose=-1,
    )


# Backwards-compatible alias (previously the only model builder in this module).
build_model = build_xgb_model

MODEL_BUILDERS = {
    "XGBoost": build_xgb_model,
    "CatBoost": build_catboost_model,
    "LightGBM": build_lightgbm_model,
}


def _wait_for_mlflow(uri: str, timeout: int = 60):
    import urllib.request
    start = time.time()
    while time.time() - start < timeout:
        try:
            urllib.request.urlopen(uri, timeout=2)
            return True
        except Exception:
            time.sleep(1)
    return False


def _evaluate(model, X, y, prefix: str) -> dict:
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]
    return {
        f"{prefix}_accuracy": accuracy_score(y, y_pred),
        f"{prefix}_precision": precision_score(y, y_pred, zero_division=0),
        f"{prefix}_recall": recall_score(y, y_pred, zero_division=0),
        f"{prefix}_f1": f1_score(y, y_pred, zero_division=0),
        f"{prefix}_roc_auc": roc_auc_score(y, y_prob),
        f"{prefix}_pr_auc": average_precision_score(y, y_prob),
    }


def _shap_summary_plot(classifier, preprocessor, X_val, feature_names, out_path: Path):
    import shap

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X_val_t = preprocessor.transform(X_val)
    # shap.TreeExplainer works generically for XGBoost/LightGBM/CatBoost sklearn
    # wrappers, unlike the XGBoost-only Booster API.
    explainer = shap.TreeExplainer(classifier)
    sample = X_val_t[:500]
    shap_values = explainer.shap_values(sample)
    if isinstance(shap_values, list):  # some CatBoost/older SHAP versions return [class0, class1]
        shap_values = shap_values[1]
    shap.summary_plot(shap_values, features=sample, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    # Ensure artifact directories exist
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    mlflow.set_tracking_uri(mlflow_uri)
    if not _wait_for_mlflow(mlflow_uri, timeout=60):
        logger.warning("MLflow server not reachable; continuing without remote tracking.")

    mlflow.set_experiment("credit_risk_default_prediction")

    logger.info("Loading data from %s", DATA_PATH)
    df = load_data(DATA_PATH)
    X_train, X_val, X_test, y_train, y_val, y_test = prepare_data(df)

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1.0
    logger.info(
        "Class balance in training set: %d negative / %d positive (scale_pos_weight=%.3f)",
        neg_count, pos_count, scale_pos_weight,
    )

    comparison = {}
    champion = None  # {"model_type", "pipeline", "metrics", "run_id"}

    for model_type, builder in MODEL_BUILDERS.items():
        logger.info("=== Training %s ===", model_type)
        classifier = builder(scale_pos_weight=scale_pos_weight)
        pipeline = build_full_pipeline(classifier)
        pipeline.fit(X_train, y_train)

        preprocessor = pipeline.named_steps["preprocessor"]
        feature_names = get_feature_names(preprocessor)

        metrics = {}
        metrics.update(_evaluate(pipeline, X_val, y_val, "val"))
        metrics.update(_evaluate(pipeline, X_test, y_test, "test"))
        logger.info("%s metrics: %s", model_type, metrics)

        # Per-model SHAP summary plot (best-effort - never blocks training).
        shap_path = ARTIFACTS_DIR / f"shap_summary_{model_type.lower()}.png"
        try:
            # Run the upstream cleaning/FE steps to get the exact features the
            # classifier was trained on, matching what the "preprocessor" step expects.
            X_val_transformed = X_val
            for name, step in pipeline.steps[:-2]:  # everything before preprocessor/classifier
                X_val_transformed = step.transform(X_val_transformed)
            _shap_summary_plot(classifier, preprocessor, X_val_transformed, feature_names, shap_path)
            logger.info("SHAP summary saved to %s", shap_path)
        except Exception as e:
            logger.warning("SHAP could not be generated for %s: %s", model_type, e)
            shap_path = None

        # Log this model as its own MLflow run under the shared experiment.
        with mlflow.start_run(run_name=f"{model_type.lower()}_credit_risk") as run:
            mlflow.set_tag("model_type", model_type)
            mlflow.log_params(
                {
                    **{f"clf__{k}": v for k, v in classifier.get_params().items()},
                    "features_numeric": NUMERIC_FEATURES,
                    "features_categorical": CATEGORICAL_FEATURES,
                }
            )
            mlflow.log_metrics(metrics)
            if shap_path and shap_path.exists():
                mlflow.log_artifact(str(shap_path))
            mlflow.sklearn.log_model(pipeline, "model")
            run_id = run.info.run_id

        comparison[model_type] = {**metrics, "mlflow_run_id": run_id}

        # Persist every trained model (not just the champion) so the API/dashboard
        # can offer a model-selection dropdown at inference time.
        per_model_path = MODELS_DIR / f"pipeline_{model_type.lower()}.joblib"
        joblib.dump(pipeline, per_model_path)
        joblib.dump(feature_names, MODELS_DIR / f"feature_names_{model_type.lower()}.joblib")

        if champion is None or metrics[CHAMPION_METRIC] > champion["metrics"][CHAMPION_METRIC]:
            champion = {
                "model_type": model_type,
                "pipeline": pipeline,
                "metrics": metrics,
                "run_id": run_id,
                "feature_names": feature_names,
            }

    logger.info(
        "Champion model: %s (%s=%.4f)",
        champion["model_type"], CHAMPION_METRIC, champion["metrics"][CHAMPION_METRIC],
    )

    # Save the full model comparison for transparency/dashboard display.
    with open(MODELS_DIR / "model_comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)

    # Persist champion artifacts.
    champion_pipeline = champion["pipeline"]
    champion_classifier = champion_pipeline.named_steps["classifier"]
    feature_names = champion["feature_names"]

    model_path = MODELS_DIR / "pipeline.joblib"
    joblib.dump(champion_pipeline, model_path)
    joblib.dump(feature_names, MODELS_DIR / "feature_names.joblib")
    logger.info("Champion model (%s) saved to %s", champion["model_type"], model_path)

    importance = {
        name: float(imp)
        for name, imp in zip(feature_names, champion_classifier.feature_importances_)
    }
    importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))
    with open(MODELS_DIR / "feature_importance.json", "w") as f:
        json.dump(importance, f, indent=2)

    metrics_with_meta = {
        **champion["metrics"],
        "mlflow_run_id": champion["run_id"],
        "model_type": champion["model_type"],
        "champion_metric": CHAMPION_METRIC,
        "all_models": {k: v[CHAMPION_METRIC] for k, v in comparison.items()},
    }
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(metrics_with_meta, f, indent=2)

    with open(MODELS_DIR / "champion_info.json", "w") as f:
        json.dump(
            {
                "model_type": champion["model_type"],
                "mlflow_run_id": champion["run_id"],
                "available_models": list(MODEL_BUILDERS.keys()),
            },
            f,
            indent=2,
        )

    try:
        mlflow.register_model(f"runs:/{champion['run_id']}/model", "CreditRiskModel")
        logger.info("Champion model registered as CreditRiskModel")
    except Exception as e:
        logger.warning("Could not register champion model: %s", e)


if __name__ == "__main__":
    main()
