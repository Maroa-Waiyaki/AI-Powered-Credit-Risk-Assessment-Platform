# Credit Risk Analysis & Decisioning Platform

A production-style, end-to-end machine learning system for credit risk assessment and loan default prediction.

> **Full technical documentation:** see [`notebooks/02_project_documentation.ipynb`](notebooks/02_project_documentation.ipynb) for a complete, step-by-step walkthrough of every part of this system (data pipeline, training, API, batch processing, dashboard, database, tests, and a chronological changelog of everything implemented).

## What this project demonstrates

- **EDA and feature engineering** in a reusable `src` package
- **XGBoost** binary classification with MLflow tracking, tuned for class imbalance via dynamic `scale_pos_weight`
- **SHAP**-style model explainability
- **FastAPI** prediction service with PostgreSQL persistence
- **Vectorized batch prediction** with background database saving and live progress tracking (no request timeouts, no blocking)
- **Django** dashboard for business users
- **Docker Compose** orchestration for local and cloud-ready deployment
- Automated **tests** and CI/CD scaffolding

## Tech stack

```
Data: pandas, scikit-learn, XGBoost, SHAP
Tracking: MLflow (PostgreSQL backend)
API: FastAPI, SQLAlchemy, Pydantic
Dashboard: Django, Bootstrap, Chart.js
Infra: Docker, Docker Compose, PostgreSQL
CI/CD: GitHub Actions
```

## Quick start

1. Clone the repository.
2. Ensure Docker and Docker Compose are installed.
3. Copy the example environment file if needed:

   ```bash
   cp .env.example .env
   ```

4. Build and start the platform:

   ```bash
   docker compose up -d --build
   ```

5. Wait a minute for the training service to finish and the API to become healthy.
6. Open the services:

   - Dashboard: [http://localhost:8080](http://localhost:8080)
   - FastAPI docs: [http://localhost:8000/docs](http://localhost:8000/docs)
   - MLflow UI: [http://localhost:5000](http://localhost:5000)
   - PostgreSQL: `localhost:5432`

## Project structure

```
.
├── data/               # Raw and processed data
├── notebooks/          # EDA and modeling notebooks
├── src/                # Reusable ML pipeline
│   ├── config.py
│   ├── pipeline.py
│   ├── train.py
│   └── predict.py
├── app/                # FastAPI prediction service
│   ├── main.py
│   ├── models.py
│   ├── schemas.py
│   └── db.py
├── dashboard/          # Django web application
│   ├── manage.py
│   ├── dashboard/
│   └── risk/
├── models/             # Trained artifacts
├── artifacts/          # SHAP plots and reports
├── tests/              # pytest suite
├── docker-compose.yml
├── Dockerfile
└── requirements.txt
```

## Architecture

```
[credit_risk_dataset.csv]
        |
        v
[src/pipeline.py]  ->  clean + feature engineering
        |
        v
[src/train.py]     ->  XGBoost, MLflow, SHAP
        |
        v
[models/pipeline.joblib]
        |
        v
[FastAPI]   ->   /predict  ->  PostgreSQL
        |
        v
[Django Dashboard]
```

## Example prediction

Visit the FastAPI docs at `http://localhost:8000/docs` and try:

```json
{
  "person_age": 30,
  "person_income": 60000,
  "person_home_ownership": "RENT",
  "person_emp_length": 5,
  "loan_intent": "PERSONAL",
  "loan_grade": "B",
  "loan_amnt": 10000,
  "loan_int_rate": 10.5,
  "loan_percent_income": 0.17,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 6
}
```

Example response:

```json
{
  "probability": 0.087,
  "risk_level": "LOW",
  "recommendation": "APPROVE",
  "model_name": "CreditRiskXGBoost",
  "model_version": "1.0.0",
  "explanation": [...]
}
```

## Local virtual environment (optional)

If you prefer not to use Docker:

```bash
python -m venv venv
source venv/bin/activate  # or .\venv\Scripts\activate on Windows
pip install -r requirements.txt
python -m src.train
uvicorn app.main:app --reload
python dashboard/manage.py runserver
```

## Testing

```bash
pytest
```

## Deployment

The repository includes a `docker-compose.yml` ready for cloud VMs or AWS/Azure container services. For Kubernetes/Terraform, add manifests only after the Docker stack is stable.
