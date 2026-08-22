import json
import logging
import os
import time
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import DATA_PATH, MODELS_DIR, ARTIFACTS_DIR, NUMERIC_FEATURES, CATEGORICAL_FEATURES
from src.pipeline import load_data, build_preprocessor, get_feature_names, prepare_data

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def build_model(scale_pos_weight: float = 1.0):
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

    preprocessor = build_preprocessor()
    classifier = build_model(scale_pos_weight=scale_pos_weight)
    model = Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])

    logger.info("Training XGBoost model...")
    model.fit(X_train, y_train)

    # Validation metrics
    y_val_pred = model.predict(X_val)
    y_val_prob = model.predict_proba(X_val)[:, 1]
    metrics = {
        "val_accuracy": accuracy_score(y_val, y_val_pred),
        "val_precision": precision_score(y_val, y_val_pred, zero_division=0),
        "val_recall": recall_score(y_val, y_val_pred, zero_division=0),
        "val_f1": f1_score(y_val, y_val_pred, zero_division=0),
        "val_roc_auc": roc_auc_score(y_val, y_val_prob),
    }
    # Test metrics
    y_test_pred = model.predict(X_test)
    y_test_prob = model.predict_proba(X_test)[:, 1]
    metrics.update(
        {
            "test_accuracy": accuracy_score(y_test, y_test_pred),
            "test_precision": precision_score(y_test, y_test_pred, zero_division=0),
            "test_recall": recall_score(y_test, y_test_pred, zero_division=0),
            "test_f1": f1_score(y_test, y_test_pred, zero_division=0),
            "test_roc_auc": roc_auc_score(y_test, y_test_prob),
        }
    )

    logger.info("Validation metrics: %s", metrics)
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # SHAP summary plot
    try:
        import shap
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        X_val_t = preprocessor.transform(X_val)
        feature_names = get_feature_names(preprocessor)
        explainer = shap.Explainer(classifier, X_val_t, feature_names=feature_names)
        shap_values = explainer(X_val_t[:500])
        shap.summary_plot(shap_values, features=X_val_t[:500], feature_names=feature_names, show=False)
        plt.tight_layout()
        shap_path = ARTIFACTS_DIR / "shap_summary.png"
        plt.savefig(shap_path, dpi=150)
        plt.close()
        logger.info("SHAP summary saved to %s", shap_path)
    except Exception as e:
        logger.warning("SHAP could not be generated: %s", e)

    # Save artifacts locally
    model_path = MODELS_DIR / "pipeline.joblib"
    joblib.dump(model, model_path)
    joblib.dump(get_feature_names(preprocessor), MODELS_DIR / "feature_names.joblib")
    logger.info("Model saved to %s", model_path)

    # Save feature importances for dashboard
    feature_names = get_feature_names(preprocessor)
    importance = {
        name: float(imp)
        for name, imp in zip(feature_names, classifier.feature_importances_)
    }
    importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))
    with open(MODELS_DIR / "feature_importance.json", "w") as f:
        json.dump(importance, f, indent=2)

    # Log to MLflow
    with mlflow.start_run(run_name="xgboost_credit_risk_v1") as run:
        mlflow.log_params(
            {
                **classifier.get_params(),
                "features_numeric": NUMERIC_FEATURES,
                "features_categorical": CATEGORICAL_FEATURES,
            }
        )
        mlflow.log_metrics(metrics)

        # Persist run_id alongside metrics so served predictions can be traced
        # back to the exact training run that produced the model.
        metrics_with_run = {**metrics, "mlflow_run_id": run.info.run_id}
        with open(MODELS_DIR / "metrics.json", "w") as f:
            json.dump(metrics_with_run, f, indent=2)

        mlflow.log_artifact(str(MODELS_DIR / "metrics.json"))
        shap_path = ARTIFACTS_DIR / "shap_summary.png"
        if shap_path.exists():
            mlflow.log_artifact(str(shap_path))
        mlflow.sklearn.log_model(model, "model")

        try:
            mlflow.register_model(f"runs:/{run.info.run_id}/model", "CreditRiskXGBoost")
            logger.info("Model registered as CreditRiskXGBoost")
        except Exception as e:
            logger.warning("Could not register model: %s", e)


if __name__ == "__main__":
    main()
