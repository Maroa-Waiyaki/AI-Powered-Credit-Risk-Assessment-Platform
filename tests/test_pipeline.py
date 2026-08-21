import pandas as pd
import pytest
from src.pipeline import load_data, clean_data, build_preprocessor, prepare_data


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


def test_preprocessor_fit():
    df = load_data()
    X_train, *_ = prepare_data(df, test_size=0.3, val_size=0.1)
    preprocessor = build_preprocessor()
    X_t = preprocessor.fit_transform(X_train)
    assert X_t.shape[0] == len(X_train)
    assert X_t.shape[1] > 0
