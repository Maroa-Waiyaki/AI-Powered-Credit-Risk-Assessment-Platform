"""Custom, leakage-safe data cleaning and feature engineering transformers.

All transformers implement the scikit-learn fit/transform API and operate on
pandas DataFrames so they can be chained inside a single sklearn ``Pipeline``
together with the final ``ColumnTransformer`` + classifier. Any statistic used
for imputation or outlier-capping (medians, IQR bounds, group medians) is
learned via ``fit`` on the training fold only, then reused as-is on
validation/test/production data - this avoids leaking information from
held-out data into the transformation.
"""
import logging

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

logger = logging.getLogger(__name__)


class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """Impute missing values in ``target_col`` using the median of ``target_col``
    within each group of ``group_col``, falling back to the global median for
    groups that are entirely missing or unseen at inference time.

    Example: impute missing ``loan_int_rate`` using the median interest rate
    charged for that applicant's ``loan_grade`` (much more informative than a
    single global median, since interest rate is strongly grade-dependent).
    """

    def __init__(self, target_col: str, group_col: str):
        self.target_col = target_col
        self.group_col = group_col

    def fit(self, X: pd.DataFrame, y=None):
        self.global_median_ = X[self.target_col].median()
        self.group_medians_ = X.groupby(self.group_col)[self.target_col].median()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        missing = X[self.target_col].isna()
        if missing.any():
            fill_values = X.loc[missing, self.group_col].map(self.group_medians_)
            fill_values = fill_values.fillna(self.global_median_)
            X.loc[missing, self.target_col] = fill_values
        return X


class AgeBinGroupImputer(BaseEstimator, TransformerMixin):
    """Impute missing values in ``target_col`` using the median of ``target_col``
    within quantile bins of ``age_col``, computed at fit time.

    Example: impute missing ``person_emp_length`` using the median employment
    length of applicants in a similar age bracket, since employment length is
    naturally bounded by age.
    """

    def __init__(self, target_col: str, age_col: str, n_bins: int = 5):
        self.target_col = target_col
        self.age_col = age_col
        self.n_bins = n_bins

    def fit(self, X: pd.DataFrame, y=None):
        self.global_median_ = X[self.target_col].median()
        try:
            _, self.bin_edges_ = pd.qcut(X[self.age_col], q=self.n_bins, retbins=True, duplicates="drop")
        except ValueError:
            self.bin_edges_ = np.array([X[self.age_col].min() - 1, X[self.age_col].max() + 1])
        age_bins = pd.cut(X[self.age_col], bins=self.bin_edges_, include_lowest=True)
        self.bin_medians_ = X.groupby(age_bins, observed=False)[self.target_col].median()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        missing = X[self.target_col].isna()
        if missing.any():
            age_bins = pd.cut(X.loc[missing, self.age_col], bins=self.bin_edges_, include_lowest=True)
            fill_values = age_bins.map(self.bin_medians_).astype(float)
            fill_values = fill_values.fillna(self.global_median_)
            X.loc[missing, self.target_col] = fill_values
        return X


class IQRCapper(BaseEstimator, TransformerMixin):
    """Winsorize (cap) outliers in numeric columns using the IQR rule, with
    bounds learned from the training fold only.

    Any value below ``Q1 - factor * IQR`` or above ``Q3 + factor * IQR`` is
    clipped to that bound instead of being dropped, which preserves sample
    size while neutralizing the influence of extreme values on distance-based
    steps (e.g. `StandardScaler`) and gradient-boosted splits.
    """

    def __init__(self, columns, factor: float = 1.5):
        self.columns = list(columns)
        self.factor = factor

    def fit(self, X: pd.DataFrame, y=None):
        self.bounds_ = {}
        for col in self.columns:
            q1 = X[col].quantile(0.25)
            q3 = X[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - self.factor * iqr
            upper = q3 + self.factor * iqr
            self.bounds_[col] = (lower, upper)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col, (lower, upper) in self.bounds_.items():
            X[col] = X[col].clip(lower=lower, upper=upper)
        return X


AGE_BUCKET_BINS = [17, 25, 35, 45, 60, 100]
AGE_BUCKET_LABELS = ["18-25", "26-35", "36-45", "46-60", "60+"]

INCOME_BUCKET_BINS = [-1, 25000, 50000, 75000, 100000, np.inf]
INCOME_BUCKET_LABELS = ["<25k", "25k-50k", "50k-75k", "75k-100k", "100k+"]

ENGINEERED_NUMERIC_FEATURES = [
    "loan_to_income_ratio",
    "debt_burden_ratio",
    "income_per_year_employed",
    "credit_history_ratio",
    "emp_length_ratio",
    "log_person_income",
    "log_loan_amnt",
]

ENGINEERED_CATEGORICAL_FEATURES = [
    "age_bucket",
    "income_bucket",
]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless derived-feature generation from the raw applicant fields.

    All engineered features are deterministic functions of the row (no
    fitting required), so this transformer is safe to run identically on
    train/validation/test/production data without any leakage risk.
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        # Ratio of loan size to income - reinforces/complements loan_percent_income
        # with a slightly different (non-clipped) scale.
        X["loan_to_income_ratio"] = X["loan_amnt"] / (X["person_income"] + 1.0)

        # Combines rate and loan size relative to income into a single
        # "debt burden" signal (higher = more expensive debt relative to means).
        X["debt_burden_ratio"] = (X["loan_amnt"] * X["loan_int_rate"] / 100.0) / (X["person_income"] + 1.0)

        # How much a person earns per year of employment - proxy for career progression.
        X["income_per_year_employed"] = X["person_income"] / (X["person_emp_length"] + 1.0)

        # Credit history length relative to years since the applicant could
        # plausibly have started building credit (age - 17).
        X["credit_history_ratio"] = X["cb_person_cred_hist_length"] / (X["person_age"] - 17.0).clip(lower=1.0)

        # Employment length relative to working-age years lived.
        X["emp_length_ratio"] = X["person_emp_length"] / (X["person_age"] - 17.0).clip(lower=1.0)

        # Log-transform heavily right-skewed monetary features to reduce the
        # influence of extreme values and make relationships more linear.
        X["log_person_income"] = np.log1p(X["person_income"].clip(lower=0))
        X["log_loan_amnt"] = np.log1p(X["loan_amnt"].clip(lower=0))

        # Coarse, human-interpretable buckets - useful both as extra
        # categorical signal for the model and for business reporting.
        X["age_bucket"] = pd.cut(
            X["person_age"], bins=AGE_BUCKET_BINS, labels=AGE_BUCKET_LABELS
        ).astype(str)
        X["income_bucket"] = pd.cut(
            X["person_income"], bins=INCOME_BUCKET_BINS, labels=INCOME_BUCKET_LABELS
        ).astype(str)

        return X
