"""Hand-computed fairness checks, including review and ID alignment semantics."""

import numpy as np
import pandas as pd
import pytest

from src.fairness import add_audit_groups, audit_fairness, summarize_gaps


@pytest.fixture
def customers():
    return pd.DataFrame({
        "ID": np.arange(1, 9),
        "y": [0, 0, 1, 1, 0, 1, 0, 1],
        "SEX": [1, 1, 1, 1, 2, 2, 2, 2],
        "AGE": [29, 30, 39, 40, 49, 50, 59, 60],
        "EDUCATION": [1, 1, 2, 2, 3, 3, 4, 5],
        "MARRIAGE": [1, 1, 2, 2, 3, 3, 0, 0],
    })


@pytest.fixture
def predictions():
    return pd.DataFrame({
        "ID": np.arange(1, 9),
        "strategy": "S3",
        "probability": [0.8, 0.2, 0.3, 0.7, 0.9, 0.1, 0.1, 0.9],
        "decision": ["HIGH_RISK", "LOW_RISK", "LOW_RISK", "HIGH_RISK",
                     "REVIEW", "REVIEW", "REVIEW", "REVIEW"],
        "source": "hand_computed_unit_test_only",
        "model": "toy",
    })


def overall(audit):
    return audit.loc[audit["group"].eq("OVERALL")].iloc[0]


def test_review_denominators_are_explicit(customers, predictions):
    row = overall(audit_fairness(customers, predictions, min_group_size=1, min_class_size=1))
    assert row["n"] == 8
    assert row["n_default"] == row["n_nondefault"] == 4
    assert row["actual_default_rate"] == 0.5
    assert row["predicted_default_rate"] == 0.5
    assert row["classifier_fpr"] == row["classifier_fnr"] == 0.5
    assert row["fpr"] == row["fnr"] == 0.25
    assert row["automatic_fpr"] == row["automatic_fnr"] == 0.5
    assert row["automatic_n_default"] == row["automatic_n_nondefault"] == 2
    assert row["review_rate"] == row["automatic_coverage"] == 0.5
    assert row["low_risk_rate"] == row["high_risk_rate"] == 0.25
    assert row["low_risk_rate"] + row["review_rate"] + row["high_risk_rate"] == 1
    assert row["default_review_rate"] == row["nondefault_review_rate"] == 0.5
    assert row["automatic_accuracy"] == 0.5
    assert not row["is_unstable"]


def test_prediction_join_uses_id_not_row_order(customers, predictions):
    expected = audit_fairness(customers, predictions)
    shuffled = audit_fairness(
        customers.sample(frac=1, random_state=2),
        predictions.sample(frac=1, random_state=3).reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(expected, shuffled)


def test_review_is_not_rejection_and_all_review_is_undefined(customers, predictions):
    audit = audit_fairness(customers, predictions)
    row = audit.loc[audit["group"].eq("SEX") & audit["group_value"].eq("female (2)")].iloc[0]
    assert row["review_rate"] == 1
    assert row["high_risk_rate"] == row["low_risk_rate"] == 0
    assert row["fpr"] == row["fnr"] == 0
    assert np.isnan(row["automatic_fpr"])
    assert np.isnan(row["automatic_fnr"])
    assert np.isnan(row["automatic_accuracy"])
    assert row["is_unstable"]
    assert "automatic_n_default<30" in row["stability_note"]


def test_missing_class_returns_nan_not_zero(customers, predictions):
    customers["y"] = 0
    row = overall(audit_fairness(customers, predictions))
    assert np.isnan(row["fnr"])
    assert np.isnan(row["classifier_fnr"])
    assert np.isnan(row["default_review_rate"])
    assert "n_default<30" in row["stability_note"]


def test_fixed_age_boundary_and_unknown_values(customers, predictions):
    grouped = add_audit_groups(customers)
    assert grouped["AGE_GROUP"].tolist() == [
        "<30", "30-39", "30-39", "40-49", "40-49", "50-59", "50-59", "60+"
    ]
    customers.loc[0, "AGE"] = np.nan
    customers.loc[1, "SEX"] = np.nan
    audit = audit_fairness(customers, predictions)
    assert "unknown" in audit.loc[audit["group"].eq("AGE_GROUP"), "group_value"].tolist()
    assert "unknown (missing)" in audit.loc[audit["group"].eq("SEX"), "group_value"].tolist()
    assert "undocumented (5)" in audit.loc[audit["group"].eq("EDUCATION"), "group_value"].tolist()
    assert "undocumented (0)" in audit.loc[audit["group"].eq("MARRIAGE"), "group_value"].tolist()
    for column in ("SEX", "AGE_GROUP", "EDUCATION", "MARRIAGE"):
        assert audit.loc[audit["group"].eq(column), "n"].sum() == len(customers)


def test_duplicate_ids_fail(customers, predictions):
    with pytest.raises(ValueError, match="data.ID must be unique"):
        audit_fairness(pd.concat([customers, customers.iloc[[0]]]), predictions)
    with pytest.raises(ValueError, match="unique .*ID, strategy"):
        audit_fairness(customers, pd.concat([predictions, predictions.iloc[[0]]]))


def test_incomplete_or_extra_id_coverage_fails(customers, predictions):
    with pytest.raises(ValueError, match="coverage mismatch"):
        audit_fairness(customers, predictions.iloc[:-1])
    predictions.loc[0, "ID"] = 999
    with pytest.raises(ValueError, match="coverage mismatch"):
        audit_fairness(customers, predictions)


@pytest.mark.parametrize("bad_probability", [-0.1, 1.1, np.nan, np.inf, "not-a-number"])
def test_probability_validation(customers, predictions, bad_probability):
    predictions["probability"] = predictions["probability"].astype(object)
    predictions.loc[0, "probability"] = bad_probability
    with pytest.raises(ValueError):
        audit_fairness(customers, predictions)


@pytest.mark.parametrize("column,value", [("decision", "REJECTED"), ("strategy", ""),
                                           ("strategy", np.nan), ("ID", np.nan)])
def test_prediction_contract_validation(customers, predictions, column, value):
    predictions.loc[0, column] = value
    with pytest.raises(ValueError):
        audit_fairness(customers, predictions)


def test_binary_policies_have_full_automatic_coverage(customers, predictions):
    predictions["decision"] = np.where(predictions["probability"].ge(0.5), "HIGH_RISK", "LOW_RISK")
    predictions["strategy"] = "S0"
    row = overall(audit_fairness(customers, predictions))
    assert row["review_rate"] == 0
    assert row["automatic_coverage"] == 1
    assert row["fpr"] == row["automatic_fpr"] == row["classifier_fpr"]
    assert row["fnr"] == row["automatic_fnr"] == row["classifier_fnr"]


def test_multiple_strategies_and_metadata(customers, predictions):
    second = predictions.copy()
    second["strategy"] = "S0"
    second["decision"] = "LOW_RISK"
    audit = audit_fairness(customers, pd.concat([predictions, second], ignore_index=True))
    rows = audit.loc[audit["group"].eq("OVERALL")].set_index("strategy")
    assert set(rows.index) == {"S0", "S3"}
    assert rows.loc["S0", "fnr"] == 1
    assert rows.loc["S3", "fnr"] == 0.25
    assert (audit["model"] == "toy").all()
    assert (audit["source"] == "hand_computed_unit_test_only").all()


def test_gaps_keep_small_sample_warning(customers, predictions):
    gaps = summarize_gaps(audit_fairness(customers, predictions))
    row = gaps.loc[gaps["group"].eq("SEX") & gaps["metric"].eq("review_rate")].iloc[0]
    assert row["n_groups_with_defined_rate"] == 2
    assert row["max_minus_min_gap"] == 1
    assert row["includes_unstable_group"]
    auto_row = gaps.loc[gaps["group"].eq("SEX") & gaps["metric"].eq("automatic_fpr")].iloc[0]
    assert auto_row["n_groups_with_defined_rate"] == 1
    assert np.isnan(auto_row["max_minus_min_gap"])


def test_custom_groups_and_overall_only(customers, predictions):
    audit = audit_fairness(customers, predictions, group_columns=[])
    assert len(audit) == 1
    with pytest.raises(ValueError, match="missing requested audit group"):
        audit_fairness(customers, predictions, group_columns=["not-present"])


def test_label_and_metadata_validation(customers, predictions):
    customers.loc[0, "y"] = 2
    with pytest.raises(ValueError, match="binary"):
        audit_fairness(customers, predictions)
    customers.loc[0, "y"] = 0
    predictions.loc[0, "source"] = "different_source"
    with pytest.raises(ValueError, match="constant"):
        audit_fairness(customers, predictions)
