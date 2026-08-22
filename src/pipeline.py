import logging
from typing import Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SklearnPipeline

from src.config import DATA_PATH, TARGET, NUMERIC_FEATURES, CATEGORICAL_FEATURES, ALL_NUMERIC_FEATURES, ALL_CATEGORICAL_FEATURES
from src.features import GroupMedianImputer, AgeBinGroupImputer, IQRCapper, FeatureEngineer

logger = logging.getLogger(__name__)


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # clip obvious data-entry outliers
    df["person_age"] = df["person_age"].clip(lower=18, upper=100)
    df["person_emp_length"] = df["person_emp_length"].clip(lower=0, upper=50)
    # ensure target is integer
    df[TARGET] = df[TARGET].astype(int)
    return df


def build_preprocessor(
    numeric_features=ALL_NUMERIC_FEATURES, categorical_features=ALL_CATEGORICAL_FEATURES
) -> ColumnTransformer:
    """Final numeric/categorical preprocessing step.

    Operates on the *extended* feature set (raw + engineered) by default, so
    engineered ratio/log/bucket features produced by ``FeatureEngineer`` are
    scaled/encoded exactly like the raw ones. ``SimpleImputer`` here acts only
    as a safety net (e.g. for the rare column not covered by the more
    targeted imputers upstream, or unexpected NaNs at inference time) since
    the more informative group-based imputation already runs earlier in
    ``build_full_pipeline``.
    """
    numeric_transformer = SklearnPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = SklearnPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> list:
    return list(preprocessor.get_feature_names_out())


def build_full_pipeline(classifier) -> SklearnPipeline:
    """Assemble the complete, leakage-safe modeling pipeline:

    1. ``GroupMedianImputer`` - fills missing ``loan_int_rate`` using the
       median rate for that applicant's ``loan_grade``.
    2. ``AgeBinGroupImputer`` - fills missing ``person_emp_length`` using the
       median employment length for applicants in a similar age bracket.
    3. ``IQRCapper`` - winsorizes statistical outliers in key numeric columns
       using bounds learned from the training fold only.
    4. ``FeatureEngineer`` - adds ratio/log/bucket derived features.
    5. ``preprocessor`` - impute (safety net) + scale numeric, impute + one-hot
       encode categorical, over the full (raw + engineered) feature set.
    6. ``classifier`` - the estimator passed in (XGBoost/CatBoost/LightGBM/etc).

    Step names ``"preprocessor"`` and ``"classifier"`` are relied on by
    ``app/main.py`` to pull out the fitted preprocessor/classifier after
    loading the serialized pipeline, so they must not be renamed.
    """
    outlier_columns = [
        "person_income",
        "loan_amnt",
        "loan_int_rate",
        "person_emp_length",
        "cb_person_cred_hist_length",
    ]
    return SklearnPipeline(
        steps=[
            ("rate_imputer", GroupMedianImputer(target_col="loan_int_rate", group_col="loan_grade")),
            ("emp_imputer", AgeBinGroupImputer(target_col="person_emp_length", age_col="person_age")),
            ("outlier_capper", IQRCapper(columns=outlier_columns)),
            ("feature_engineer", FeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def prepare_data(df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.125, random_state: int = 42):
    df = clean_data(df)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    val_frac = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_frac, random_state=random_state, stratify=y_train
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
