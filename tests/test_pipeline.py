import numpy as np
import pandas as pd
import pytest
from src.pipeline import load_data, clean_data, build_preprocessor, prepare_data
from src.config import NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET


@pytest.fixture
def synthetic_df():
    """Small synthetic dataset with the same schema as the real credit-risk data,
    used to keep pipeline tests fast and independent of the real CSV file."""
    rng = np.random.default_rng(42)
    n = 200
    return pd.DataFrame(
        {
            "person_age": rng.integers(18, 70, n),
            "person_income": rng.integers(15000, 150000, n),
            "person_home_ownership": rng.choice(["RENT", "OWN", "MORTGAGE"], n),
            "person_emp_length": rng.integers(0, 30, n),
            "loan_intent": rng.choice(["PERSONAL", "EDUCATION", "MEDICAL"], n),
            "loan_grade": rng.choice(["A", "B", "C", "D"], n),
            "loan_amnt": rng.integers(1000, 35000, n),
            "loan_int_rate": rng.uniform(5, 25, n),
            "loan_percent_income": rng.uniform(0.01, 0.6, n),
            "cb_person_default_on_file": rng.choice(["Y", "N"], n),
            "cb_person_cred_hist_length": rng.integers(1, 30, n),
            TARGET: rng.integers(0, 2, n),
        }
    )


def test_load_data():
    df = load_data()
    assert not df.empty
    assert "loan_status" in df.columns


def test_clean_data_clip_outliers():
    df = pd.DataFrame(
        [
            {"person_age": 200, "person_emp_length": 300, "loan_status": 1},
            {"person_age": 25, "person_emp_length": 5, "loan_status": 0},
        ]
    )
    cleaned = clean_data(df)
    assert cleaned["person_age"].max() <= 100
    assert cleaned["person_emp_length"].max() <= 50


def test_preprocessor_fit(synthetic_df):
    X_train, *_ = prepare_data(synthetic_df, test_size=0.3, val_size=0.1)
    preprocessor = build_preprocessor()
    X_t = preprocessor.fit_transform(X_train)
    assert X_t.shape[0] == len(X_train)
    assert X_t.shape[1] > 0


def test_prepare_data_split_sizes(synthetic_df):
    X_train, X_val, X_test, y_train, y_val, y_test = prepare_data(
        synthetic_df, test_size=0.2, val_size=0.1
    )
    total = len(X_train) + len(X_val) + len(X_test)
    assert total == len(synthetic_df)
    assert len(y_train) == len(X_train)
    assert len(y_val) == len(X_val)
    assert len(y_test) == len(X_test)


def test_preprocessor_handles_missing_values(synthetic_df):
    df = synthetic_df.copy()
    df.loc[0, "person_emp_length"] = np.nan
    df.loc[1, "loan_grade"] = np.nan
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    preprocessor = build_preprocessor()
    X_t = preprocessor.fit_transform(X)
    assert not np.isnan(X_t).any()
