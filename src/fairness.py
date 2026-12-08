"""Group fairness audit for aligned predictions and three-way risk decisions.

All rates use explicit denominators. In particular REVIEW is a separate outcome,
never silently encoded as HIGH_RISK or LOW_RISK. See report/fairness_methodology.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DECISIONS = ("LOW_RISK", "REVIEW", "HIGH_RISK")
DEFAULT_GROUPS = ("SEX", "AGE_GROUP", "EDUCATION", "MARRIAGE")
AGE_BINS = (-np.inf, 30, 40, 50, 60, np.inf)
AGE_LABELS = ("<30", "30-39", "40-49", "50-59", "60+")
CODE_LABELS = {
    "SEX": {1: "male (1)", 2: "female (2)"},
    "EDUCATION": {
        1: "graduate school (1)",
        2: "university (2)",
        3: "high school (3)",
        4: "others (4)",
    },
    "MARRIAGE": {1: "married (1)", 2: "single (2)", 3: "others (3)"},
}


def _rate(numerator: int, denominator: int) -> float:
    """Undefined rates are NaN, including when an entire class is reviewed."""
    return float(numerator / denominator) if denominator else float("nan")


def _numeric(series: pd.Series, name: str) -> pd.Series:
    try:
        values = pd.to_numeric(series, errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must contain numeric values") from exc
    if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(f"{name} must contain finite, nonmissing values")
    return values


def add_audit_groups(data: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with fixed age groups; no test-derived bin boundaries.

    Missing/invalid ages are retained in an explicit unknown group. Original
    demographic values are never overwritten by display labels.
    """
    result = data.copy()
    if "AGE" in result:
        ages = pd.to_numeric(result["AGE"], errors="coerce")
        ages = ages.where(np.isfinite(ages) & ages.gt(0))
        result["AGE_GROUP"] = pd.cut(
            ages, bins=AGE_BINS, labels=AGE_LABELS, right=False
        ).astype("object").fillna("unknown")
    return result


def _group_label(column: str, value: object) -> str:
    if pd.isna(value):
        return "unknown (missing)"
    labels = CODE_LABELS.get(column, {})
    if labels:
        try:
            numeric = float(value)
            if np.isfinite(numeric) and numeric.is_integer():
                code = int(numeric)
                return labels.get(code, f"undocumented ({code})")
        except (ValueError, TypeError):
            pass
        return f"undocumented ({value})"
    return str(value)


def _validate_inputs(
    data: pd.DataFrame, predictions: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not isinstance(data, pd.DataFrame) or not isinstance(predictions, pd.DataFrame):
        raise TypeError("data and predictions must be pandas DataFrames")
    for frame, required, name in (
        (data, {"ID", "y"}, "data"),
        (predictions, {"ID", "strategy", "probability", "decision"}, "predictions"),
    ):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")
        if not frame.columns.is_unique:
            raise ValueError(f"{name} has duplicate column names")
        if frame.empty:
            raise ValueError(f"{name} must not be empty")
        if frame["ID"].isna().any():
            raise ValueError(f"{name}.ID must not contain missing values")
    if data["ID"].duplicated().any():
        raise ValueError("data.ID must be unique")
    if predictions[["ID", "strategy"]].duplicated().any():
        raise ValueError("predictions must have unique (ID, strategy) pairs")
    if predictions["strategy"].isna().any() or not predictions["strategy"].map(
        lambda value: isinstance(value, str) and bool(value.strip())
    ).all():
        raise ValueError("strategy must contain nonempty strings")
    if not predictions["decision"].isin(DECISIONS).all():
        raise ValueError(f"decision must be one of {DECISIONS}")
    prepared_data = data.copy()
    prepared_predictions = predictions.copy()
    prepared_data["y"] = _numeric(prepared_data["y"], "data.y")
    if not prepared_data["y"].isin([0, 1]).all():
        raise ValueError("data.y must be binary 0/1")
    prepared_data["y"] = prepared_data["y"].astype(int)
    prepared_predictions["probability"] = _numeric(
        prepared_predictions["probability"], "predictions.probability"
    )
    if not prepared_predictions["probability"].between(0, 1).all():
        raise ValueError("probability must be between 0 and 1, inclusive")
    data_ids = set(prepared_data["ID"])
    for strategy, group in prepared_predictions.groupby("strategy", sort=True):
        prediction_ids = set(group["ID"])
        missing_ids = data_ids - prediction_ids
        extra_ids = prediction_ids - data_ids
        if missing_ids or extra_ids:
            raise ValueError(
                f"ID coverage mismatch for {strategy}: "
                f"{len(missing_ids)} missing, {len(extra_ids)} unexpected"
            )
        for column in ("source", "model"):
            if column in group and (
                group[column].isna().any() or group[column].nunique() != 1
            ):
                raise ValueError(f"{column} must be constant and nonmissing per strategy")
    return prepared_data, prepared_predictions


def _summarize(group: pd.DataFrame, min_group_size: int, min_class_size: int) -> dict:
    target = group["y"].to_numpy(dtype=int)
    probability = group["probability"].to_numpy(dtype=float)
    decision = group["decision"].to_numpy()
    positive = target == 1
    negative = ~positive
    high = decision == "HIGH_RISK"
    low = decision == "LOW_RISK"
    review = decision == "REVIEW"
    automatic = ~review
    classifier = probability >= 0.5
    n = len(group)
    n_default = int(positive.sum())
    n_nondefault = int(negative.sum())
    automatic_positive_n = int((positive & automatic).sum())
    automatic_negative_n = int((negative & automatic).sum())
    false_positive_n = int((negative & high).sum())
    false_negative_n = int((positive & low).sum())
    warnings = []
    if n < min_group_size:
        warnings.append(f"n<{min_group_size}")
    if n_default < min_class_size:
        warnings.append(f"n_default<{min_class_size}")
    if n_nondefault < min_class_size:
        warnings.append(f"n_nondefault<{min_class_size}")
    if automatic_positive_n < min_class_size:
        warnings.append(f"automatic_n_default<{min_class_size}")
    if automatic_negative_n < min_class_size:
        warnings.append(f"automatic_n_nondefault<{min_class_size}")
    return {
        "n": n,
        "n_default": n_default,
        "n_nondefault": n_nondefault,
        "actual_default_rate": _rate(n_default, n),
        "mean_probability": float(probability.mean()),
        "predicted_default_rate": _rate(int(classifier.sum()), n),
        "prediction_threshold": 0.5,
        "classifier_fpr": _rate(int((classifier & negative).sum()), n_nondefault),
        "classifier_fnr": _rate(int((~classifier & positive).sum()), n_default),
        "false_positive_n": false_positive_n,
        "false_negative_n": false_negative_n,
        "fpr": _rate(false_positive_n, n_nondefault),
        "fnr": _rate(false_negative_n, n_default),
        "low_risk_n": int(low.sum()),
        "review_n": int(review.sum()),
        "high_risk_n": int(high.sum()),
        "low_risk_rate": _rate(int(low.sum()), n),
        "review_rate": _rate(int(review.sum()), n),
        "high_risk_rate": _rate(int(high.sum()), n),
        "default_review_rate": _rate(int((review & positive).sum()), n_default),
        "nondefault_review_rate": _rate(int((review & negative).sum()), n_nondefault),
        "automatic_n": int(automatic.sum()),
        "automatic_n_default": automatic_positive_n,
        "automatic_n_nondefault": automatic_negative_n,
        "automatic_coverage": _rate(int(automatic.sum()), n),
        "automatic_fpr": _rate(false_positive_n, automatic_negative_n),
        "automatic_fnr": _rate(false_negative_n, automatic_positive_n),
        "automatic_accuracy": _rate(
            int(((positive & high) | (negative & low)).sum()), int(automatic.sum())
        ),
        "is_unstable": bool(warnings),
        "stability_note": "; ".join(warnings) if warnings else "ok",
    }


def audit_fairness(
    data: pd.DataFrame,
    predictions: pd.DataFrame,
    group_columns: Iterable[str] | None = None,
    min_group_size: int = 100,
    min_class_size: int = 30,
) -> pd.DataFrame:
    """Compute model and policy group metrics after a strict join on ID.

    Parameters
    ----------
    data:
        One row per ID, including binary y and audit-only demographics.
    predictions:
        One row per (ID, strategy), containing probability and decision. Every
        strategy must cover the exact data IDs. Optional source/model metadata
        must be constant within a strategy and are carried into the output.
    group_columns:
        Defaults to SEX, AGE_GROUP, EDUCATION, MARRIAGE. AGE_GROUP is computed
        from AGE using fixed boundaries. Missing groups are not dropped.
    min_group_size, min_class_size:
        Reporting warnings only. They do not suppress or change metric values.
        Class support is also checked within the automatically decided subset.

    Returns
    -------
    DataFrame:
        One overall and one row for each observed group per strategy. All rates
        are fractions in [0, 1]; undefined rates are NaN, not artificial zeros.
    """
    if (
        not isinstance(min_group_size, int)
        or isinstance(min_group_size, bool)
        or min_group_size < 1
        or not isinstance(min_class_size, int)
        or isinstance(min_class_size, bool)
        or min_class_size < 1
    ):
        raise ValueError("minimum support thresholds must be positive integers")
    prepared_data, prepared_predictions = _validate_inputs(data, predictions)
    prepared_data = add_audit_groups(prepared_data)
    groups = list(DEFAULT_GROUPS if group_columns is None else group_columns)
    if len(groups) != len(set(groups)) or not all(isinstance(c, str) for c in groups):
        raise ValueError("group_columns must contain unique column names")
    for column in groups:
        if column not in prepared_data:
            raise ValueError(f"data is missing requested audit group {column}")
        if column in {"ID", "y", "probability", "decision", "strategy", "OVERALL"}:
            raise ValueError(f"unsupported audit group {column}")
    # Restrict join columns so accidentally supplied probability/y columns in the
    # other table cannot silently shadow the authoritative input.
    data_columns = list(dict.fromkeys(["ID", "y", *groups]))
    records = []
    for strategy, strategy_predictions in prepared_predictions.groupby("strategy", sort=True):
        prediction_columns = ["ID", "probability", "decision"]
        joined = prepared_data[data_columns].merge(
            strategy_predictions[prediction_columns],
            on="ID",
            how="inner",
            validate="one_to_one",
        )
        metadata = {"strategy": strategy}
        for column in ("source", "model"):
            if column in strategy_predictions:
                metadata[column] = strategy_predictions[column].iloc[0]
        records.append(
            {**metadata, "group": "OVERALL", "group_value": "all",
             **_summarize(joined, min_group_size, min_class_size)}
        )
        for column in groups:
            labelled = joined.copy()
            label_column = "__audit_group_label__"
            if label_column in labelled:
                raise ValueError(f"reserved group name: {label_column}")
            labelled[label_column] = labelled[column].map(lambda value: _group_label(column, value))
            # Labels are scalar strings, so unknown values are retained and
            # there is no categorical groupby expansion into unobserved bins.
            for label, subgroup in labelled.groupby(label_column, sort=True, dropna=False):
                records.append(
                    {**metadata, "group": column, "group_value": label,
                     **_summarize(subgroup, min_group_size, min_class_size)}
                )
    return pd.DataFrame.from_records(records)


def summarize_gaps(audit: pd.DataFrame) -> pd.DataFrame:
    """Describe max-minus-min observed group differences, without causal claims.

    Support warnings are retained: these are descriptive point-estimate gaps,
    not statistical significance tests. An undefined rate is excluded, and a
    gap needs at least two groups with defined rates.
    """
    required = {"strategy", "group", "group_value", "n", "is_unstable"}
    if required - set(audit):
        raise ValueError(f"audit missing columns: {sorted(required - set(audit))}")
    metrics = (
        "actual_default_rate", "predicted_default_rate", "mean_probability",
        "classifier_fpr", "classifier_fnr", "fpr", "fnr", "low_risk_rate",
        "review_rate", "high_risk_rate", "automatic_fpr", "automatic_fnr",
    )
    records = []
    for (strategy, column), group in audit[audit["group"] != "OVERALL"].groupby(
        ["strategy", "group"], sort=True
    ):
        for metric in metrics:
            if metric not in group:
                continue
            valid = group.loc[group[metric].notna()]
            enough = len(valid) >= 2
            records.append({
                "strategy": strategy,
                "group": column,
                "metric": metric,
                "n_groups_with_defined_rate": len(valid),
                "minimum": float(valid[metric].min()) if len(valid) else np.nan,
                "maximum": float(valid[metric].max()) if len(valid) else np.nan,
                "max_minus_min_gap": float(valid[metric].max() - valid[metric].min()) if enough else np.nan,
                "includes_unstable_group": bool(valid["is_unstable"].any()),
            })
    return pd.DataFrame.from_records(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/fairness.csv"))
    parser.add_argument("--min-group-size", type=int, default=100)
    parser.add_argument("--min-class-size", type=int, default=30)
    parser.add_argument("--groups", nargs="+", default=list(DEFAULT_GROUPS))
    args = parser.parse_args()
    audit = audit_fairness(
        pd.read_csv(args.data), pd.read_csv(args.predictions), args.groups,
        args.min_group_size, args.min_class_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(args.output, index=False, encoding="utf-8", na_rep="")
    gap_path = args.output.with_name(f"{args.output.stem}_gaps.csv")
    summarize_gaps(audit).to_csv(gap_path, index=False, encoding="utf-8", na_rep="")
    print(f"Saved {len(audit)} audit rows to {args.output}; descriptive gaps: {gap_path}")


if __name__ == "__main__":
    main()
