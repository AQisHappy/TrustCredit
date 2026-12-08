"""Unified, stateless financial feature engineering for TrustCredit.

``build_features`` is the single owner of derived-feature formulas.  It accepts
raw financial records; ID, target, demographic and previously computed derived
columns are ignored.  Counterfactual callers must change raw fields and invoke
this function again.  No statistics are fitted on any data partition.

Amounts use the source dataset's NT$ units.  Negative raw bill amounts and
repayment-state codes are preserved.  Only the utilization/proxy numerators use
nonnegative bill amounts.  The payment/bill proxy uses a 1 NT$ denominator floor
and is not a statement repayment ratio or a causal financial measure.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

try:
    from sklearn.base import BaseEstimator, TransformerMixin
except ImportError:  # Pure feature computation does not require scikit-learn.
    class BaseEstimator:
        """Parameter-free fallback used only without optional scikit-learn."""

        def get_params(self, deep: bool = True) -> dict[str, Any]:
            return {}

        def set_params(self, **params: Any) -> "BaseEstimator":
            if params:
                raise ValueError("FeatureBuilder does not accept parameters")
            return self

    class TransformerMixin:
        """Small fit/transform adapter for the pure-data environment."""

        def fit_transform(self, X: Any, y: Any = None, **fit_params: Any) -> pd.DataFrame:
            return self.fit(X, y, **fit_params).transform(X)


STATUS_FEATURES = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_FEATURES = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYMENT_FEATURES = [f"PAY_AMT{i}" for i in range(1, 7)]
RAW_FINANCIAL_FEATURES = ["LIMIT_BAL", *STATUS_FEATURES, *BILL_FEATURES, *PAYMENT_FEATURES]
SENSITIVE_FEATURES = ["SEX", "AGE", "EDUCATION", "MARRIAGE"]
DERIVED_FEATURES = [
    "recent_utilization",
    "avg_utilization",
    "max_delay",
    "delay_count",
    "avg_payment",
    "payment_bill_proxy",
]
MODEL_FEATURES = [*RAW_FINANCIAL_FEATURES, *DERIVED_FEATURES]


def _as_frame(X_raw: Any) -> pd.DataFrame:
    """Normalize named single/batch records without modifying the caller."""
    if isinstance(X_raw, pd.DataFrame):
        frame = X_raw.copy(deep=False)
    elif isinstance(X_raw, pd.Series):
        frame = X_raw.to_frame().T
    elif isinstance(X_raw, Mapping):
        if all(pd.api.types.is_scalar(value) for value in X_raw.values()):
            frame = pd.DataFrame([X_raw])
        else:
            frame = pd.DataFrame(X_raw)
    elif isinstance(X_raw, Sequence) and not isinstance(X_raw, (str, bytes)):
        if not all(isinstance(record, Mapping) for record in X_raw):
            raise TypeError("A record batch must contain mappings with named financial fields")
        frame = pd.DataFrame(X_raw)
    else:
        raise TypeError("X_raw must be a DataFrame, Series, mapping, or sequence of mappings")
    if frame.columns.duplicated().any():
        duplicates = frame.columns[frame.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate input column names: {duplicates}")
    missing = [name for name in RAW_FINANCIAL_FEATURES if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing required raw financial fields: {missing}")
    return frame


def build_features(X_raw: Any) -> pd.DataFrame:
    """Return the ordered 19 original plus six derived financial features.

    Supports a single dict/Series, column-oriented dict, list of row dicts, and
    a DataFrame.  Existing DataFrame/Series row indices are retained.  Numeric
    strings are parsed; missing/non-numeric/infinite values and nonpositive
    credit limits raise ``ValueError`` instead of being silently imputed.
    Statistical preprocessing, if needed by a model, belongs in a pipeline
    fitted exclusively on Train.
    """
    frame = _as_frame(X_raw)
    try:
        financial = frame.loc[:, RAW_FINANCIAL_FEATURES].apply(pd.to_numeric, errors="raise").copy()
        values = financial.to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError) as exc:
        raise ValueError("All required raw financial fields must be numeric") from exc
    finite = np.isfinite(values)
    if not finite.all():
        invalid_columns = [
            name for position, name in enumerate(RAW_FINANCIAL_FEATURES)
            if not finite[:, position].all()
        ]
        raise ValueError(f"Missing or non-finite raw financial values in: {invalid_columns}")
    if (financial["LIMIT_BAL"] <= 0).any():
        raise ValueError("LIMIT_BAL must be strictly positive in NT$")

    nonnegative_bills = financial[BILL_FEATURES].clip(lower=0)
    average_bill = nonnegative_bills.mean(axis=1)
    average_payment = financial[PAYMENT_FEATURES].mean(axis=1)
    statuses = financial[STATUS_FEATURES]

    financial["recent_utilization"] = nonnegative_bills["BILL_AMT1"] / financial["LIMIT_BAL"]
    financial["avg_utilization"] = average_bill / financial["LIMIT_BAL"]
    financial["max_delay"] = statuses.max(axis=1).clip(lower=0)
    financial["delay_count"] = statuses.gt(0).sum(axis=1).astype("int64")
    financial["avg_payment"] = average_payment
    financial["payment_bill_proxy"] = average_payment / average_bill.clip(lower=1.0)

    return financial.loc[:, MODEL_FEATURES]


class FeatureBuilder(TransformerMixin, BaseEstimator):
    """Parameter-free scikit-learn adapter around :func:`build_features`."""

    def fit(self, X: Any, y: Any = None) -> "FeatureBuilder":
        build_features(X)  # Validate input; learn no sample statistics.
        self.n_features_in_ = len(RAW_FINANCIAL_FEATURES)
        self.feature_names_in_ = np.asarray(RAW_FINANCIAL_FEATURES, dtype=object)
        return self

    def transform(self, X: Any) -> pd.DataFrame:
        return build_features(X)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(MODEL_FEATURES, dtype=object)
