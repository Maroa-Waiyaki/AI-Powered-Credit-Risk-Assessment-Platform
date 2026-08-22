import csv
import io
import json
import os
import time
from pathlib import Path

import httpx
import pandas as pd
from django.conf import settings
from django.core.paginator import Paginator
from django.db.models import Avg
from django.contrib import messages
from django.http import HttpResponse, JsonResponse
from django.shortcuts import redirect, render

from .forms import BatchPredictionForm, LoanApplicationForm
from .models import CreditPrediction

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES

REQUIRED_BATCH_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

API_URL = settings.API_URL


def _api_is_healthy(timeout: int = 10):
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = httpx.get(f"{API_URL}/health", timeout=2)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def _get_available_models():
    """Fetch the list of trained models (for a model-selection dropdown) from
    the API. Falls back to an empty list if the API is unreachable."""
    try:
        r = httpx.get(f"{API_URL}/models", timeout=5)
        r.raise_for_status()
        return r.json().get("models", [])
    except Exception:
        return []


def landing(request):
    total = CreditPrediction.objects.count()
    avg_prob = CreditPrediction.objects.aggregate(avg=Avg("probability"))["avg"] or 0.0
    avg_prob_percent = round(float(avg_prob) * 100, 2)
    low_count = CreditPrediction.objects.filter(risk_level="LOW").count()
    medium_count = CreditPrediction.objects.filter(risk_level="MEDIUM").count()
    high_count = CreditPrediction.objects.filter(risk_level="HIGH").count()
    recent = CreditPrediction.objects.all()[:10]
    counts_json = json.dumps({"Low": low_count, "Medium": medium_count, "High": high_count})
    context = {
        "total": total,
        "avg_probability": round(float(avg_prob), 4),
        "avg_prob_percent": avg_prob_percent,
        "low_count": low_count,
        "medium_count": medium_count,
        "high_count": high_count,
        "counts_json": counts_json,
        "recent": recent,
    }
    return render(request, "risk/landing.html", context)


def predict_view(request):
    result = None
    error = None
    available_models = _get_available_models()
    selected_model = request.POST.get("model_type") or ""
    if request.method == "POST":
        form = LoanApplicationForm(request.POST)
        if form.is_valid():
            if _api_is_healthy(timeout=5):
                try:
                    params = {"model_type": selected_model} if selected_model else {}
                    r = httpx.post(f"{API_URL}/predict", params=params, json=form.cleaned_data, timeout=30)
                    r.raise_for_status()
                    result = r.json()
                except Exception as e:
                    error = str(e)
            else:
                error = "Prediction API is not healthy. Please try again in a few seconds."
    else:
        form = LoanApplicationForm()
    explanation_json = json.dumps(result.get("explanation", [])) if result else "[]"
    return render(request, "risk/predict.html", {
        "form": form,
        "result": result,
        "explanation_json": explanation_json,
        "error": error,
        "available_models": available_models,
        "selected_model": selected_model,
    })


def history(request):
    qs = CreditPrediction.objects.all()
    paginator = Paginator(qs, 25)
    page = request.GET.get("page", 1)
    predictions = paginator.get_page(page)
    return render(request, "risk/history.html", {"predictions": predictions})


def analytics(request):
    qs = CreditPrediction.objects.all()
    total = qs.count()
    avg_prob = qs.aggregate(avg=Avg("probability"))["avg"] or 0.0
    counts = {
        "LOW": qs.filter(risk_level="LOW").count(),
        "MEDIUM": qs.filter(risk_level="MEDIUM").count(),
        "HIGH": qs.filter(risk_level="HIGH").count(),
    }
    recent = list(qs.values("risk_level", "probability", "created_at")[:100])
    for r in recent:
        r["created_at"] = r["created_at"].isoformat() if r["created_at"] else None
    recent_json = json.dumps(recent)
    counts_json = json.dumps({"Low": counts["LOW"], "Medium": counts["MEDIUM"], "High": counts["HIGH"]})
    context = {
        "total": total,
        "avg_probability": round(float(avg_prob), 4),
        "counts": counts,
        "counts_json": counts_json,
        "recent_json": recent_json,
    }
    return render(request, "risk/analytics.html", context)


def _models_dir():
    return Path(settings.BASE_DIR).parent / "models"


def _read_json(name):
    path = _models_dir() / name
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


def wipe_predictions(request):
    if request.method == "POST":
        count, _ = CreditPrediction.objects.all().delete()
        messages.success(request, f"Cleared {count} prediction records. Starting fresh.")
        return redirect("risk:history")
    return redirect("risk:history")


def batch_predict(request):
    results = None
    error = None
    summary = None
    records = None
    job_id = None
    available_models = _get_available_models()
    selected_model = request.POST.get("model_type") or ""
    if request.method == "POST":
        form = BatchPredictionForm(request.POST, request.FILES)
        if form.is_valid():
            try:
                csv_file = request.FILES["csv_file"]
                df = pd.read_csv(io.StringIO(csv_file.read().decode("utf-8")))

                missing_cols = [c for c in REQUIRED_BATCH_COLUMNS if c not in df.columns]
                if missing_cols:
                    raise ValueError(
                        "CSV is missing required column(s): " + ", ".join(missing_cols)
                        + ". Expected columns: " + ", ".join(REQUIRED_BATCH_COLUMNS)
                    )

                records = df.to_dict(orient="records")
                numeric_cols = NUMERIC_FEATURES

                # Convert NaN/None to JSON null and clip numeric values that are present
                for i, rec in enumerate(records):
                    rec = {k: (None if pd.isna(v) else v) for k, v in rec.items()}
                    for col in numeric_cols:
                        if col in rec and rec[col] is not None:
                            try:
                                rec[col] = float(rec[col])
                            except (ValueError, TypeError):
                                rec[col] = None
                    if rec.get("person_age") is not None:
                        rec["person_age"] = max(18.0, min(100.0, rec["person_age"]))
                    if rec.get("person_emp_length") is not None:
                        rec["person_emp_length"] = max(0.0, min(50.0, rec["person_emp_length"]))
                    if rec.get("loan_percent_income") is not None:
                        rec["loan_percent_income"] = max(0.0, min(1.0, rec["loan_percent_income"]))
                    for col in ["person_income", "loan_amnt", "loan_int_rate", "cb_person_cred_hist_length"]:
                        if rec.get(col) is not None:
                            rec[col] = max(0.0, rec[col])
                    records[i] = rec

                if _api_is_healthy(timeout=10):
                    params = {"model_type": selected_model} if selected_model else {}
                    r = httpx.post(f"{API_URL}/batch-predict", params=params, json={"applications": records}, timeout=None)
                    r.raise_for_status()
                    data = r.json()
                    results = data.get("results", [])
                    job_id = data.get("job_id")
                    summary = {
                        "predicted": data.get("predicted", len(results)),
                        "low": sum(1 for x in results if x["risk_level"] == "LOW"),
                        "medium": sum(1 for x in results if x["risk_level"] == "MEDIUM"),
                        "high": sum(1 for x in results if x["risk_level"] == "HIGH"),
                    }
                else:
                    error = "Prediction API is not healthy. Please try again in a few seconds."
            except Exception as e:
                error = f"Could not process batch: {e}"
    else:
        form = BatchPredictionForm()

    records_json = json.dumps(records or [])
    results_json = json.dumps(results or [])

    return render(request, "risk/batch.html", {
        "form": form,
        "results": results,
        "summary": summary,
        "error": error,
        "records_json": records_json,
        "results_json": results_json,
        "job_id": job_id,
        "available_models": available_models,
        "selected_model": selected_model,
    })


def batch_save_progress(request, job_id):
    try:
        r = httpx.get(f"{API_URL}/batch-save-progress/{job_id}", timeout=30)
        if r.status_code == 404:
            return JsonResponse({"status": "not_found"}, status=404)
        r.raise_for_status()
        return JsonResponse(r.json())
    except Exception as e:
        # Transient connectivity issue reaching the API; not a real job failure.
        return JsonResponse({"status": "retry", "error": str(e)}, status=200)


def model_stats(request):
    metrics = _read_json("metrics.json")
    model_info = {}
    try:
        r = httpx.get(f"{API_URL}/health", timeout=5)
        if r.status_code == 200:
            model_info = r.json()
    except Exception:
        pass

    feature_importance = _read_json("feature_importance.json")
    top_features = [
        {"feature": k, "importance": float(v)}
        for k, v in list(feature_importance.items())[:15]
    ]
    top_features_json = json.dumps(top_features)

    context = {
        "model_info": model_info,
        "metrics": metrics,
        "top_features": top_features,
        "top_features_json": top_features_json,
    }
    return render(request, "risk/model_stats.html", context)
