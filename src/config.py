import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = Path(os.getenv("DATA_PATH", ROOT / "data" / "raw" / "credit_risk_dataset.csv"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "models"))
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", ROOT / "artifacts"))

TARGET = "loan_status"

NUMERIC_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

CATEGORICAL_FEATURES = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]

# Additional features derived by src.features.FeatureEngineer from the raw
# fields above. These are internal to the training/serving pipeline only -
# the public API/dashboard input schema is unaffected, since they are always
# computed automatically from the raw NUMERIC_FEATURES/CATEGORICAL_FEATURES.
from src.features import ENGINEERED_NUMERIC_FEATURES, ENGINEERED_CATEGORICAL_FEATURES  # noqa: E402

ALL_NUMERIC_FEATURES = NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES
ALL_CATEGORICAL_FEATURES = CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL_FEATURES
