import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.pipeline import load_data, clean_data, build_preprocessor, build_full_pipeline, prepare_data
from src.config import NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET
from src.features import GroupMedianImputer, AgeBinGroupImputer, IQRCapper, FeatureEngineer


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
    engineered = FeatureEngineer().fit_transform(X_train)
    preprocessor = build_preprocessor()
    X_t = preprocessor.fit_transform(engineered)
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


def test_feature_engineer_adds_expected_columns(synthetic_df):
    X = synthetic_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    engineered = FeatureEngineer().fit_transform(X)
    for col in [
        "loan_to_income_ratio", "debt_burden_ratio", "income_per_year_employed",
        "credit_history_ratio", "emp_length_ratio", "log_person_income",
        "log_loan_amnt", "age_bucket", "income_bucket",
    ]:
        assert col in engineered.columns
    assert not engineered["loan_to_income_ratio"].isna().any()


def test_group_median_imputer_fills_missing():
    df = pd.DataFrame({
        "loan_grade": ["A", "A", "B", "B", "B"],
        "loan_int_rate": [5.0, 7.0, 10.0, 12.0, np.nan],
    })
    imputer = GroupMedianImputer(target_col="loan_int_rate", group_col="loan_grade")
    result = imputer.fit_transform(df)
    assert not result["loan_int_rate"].isna().any()
    # Missing value belonged to grade B -> should be filled with grade B's median (11.0)
    assert result.loc[4, "loan_int_rate"] == pytest.approx(11.0)


def test_age_bin_group_imputer_fills_missing():
    df = pd.DataFrame({
        "person_age": [20, 22, 40, 42, 45],
        "person_emp_length": [1.0, 3.0, 15.0, 17.0, np.nan],
    })
    imputer = AgeBinGroupImputer(target_col="person_emp_length", age_col="person_age", n_bins=2)
    result = imputer.fit_transform(df)
    assert not result["person_emp_length"].isna().any()


def test_iqr_capper_bounds_outliers():
    df = pd.DataFrame({"loan_amnt": [1000, 1100, 1050, 1200, 1000000]})
    capper = IQRCapper(columns=["loan_amnt"])
    capper.fit(df)
    result = capper.transform(df)
    lower, upper = capper.bounds_["loan_amnt"]
    assert result["loan_amnt"].max() == pytest.approx(upper)
    assert result["loan_amnt"].max() < 1000000


def test_preprocessor_handles_missing_values(synthetic_df):
    df = synthetic_df.copy()
    df.loc[0, "person_emp_length"] = np.nan
    df.loc[1, "loan_grade"] = np.nan
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    engineered = FeatureEngineer().fit_transform(X)
    preprocessor = build_preprocessor()
    X_t = preprocessor.fit_transform(engineered)
    assert not np.isnan(X_t).any()


def test_build_full_pipeline_end_to_end(synthetic_df):
    X_train, X_val, *_rest, y_train, y_val, _y_test = prepare_data(synthetic_df, test_size=0.3, val_size=0.1)
    # Lightweight classifier keeps this test fast; only pipeline wiring is under test.
    pipeline = build_full_pipeline(LogisticRegression(max_iter=200))
    pipeline.fit(X_train, y_train)
    probs = pipeline.predict_proba(X_val)[:, 1]
    assert len(probs) == len(X_val)
    assert ((probs >= 0) & (probs <= 1)).all()
    assert pipeline.named_steps["preprocessor"] is not None
    assert pipeline.named_steps["classifier"] is not None
