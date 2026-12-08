"""Hand-calculated feature and boundary tests; runnable with unittest or pytest."""

import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.features import (
    BILL_FEATURES,
    DERIVED_FEATURES,
    MODEL_FEATURES,
    PAYMENT_FEATURES,
    RAW_FINANCIAL_FEATURES,
    SENSITIVE_FEATURES,
    STATUS_FEATURES,
    FeatureBuilder,
    build_features,
)


def example_record():
    return {
        "LIMIT_BAL": 100,
        **dict(zip(STATUS_FEATURES, [-2, -1, 0, 1, 3, 2])),
        **dict(zip(BILL_FEATURES, [-20, 200, 300, 0, 100, 0])),
        **dict(zip(PAYMENT_FEATURES, [10, 20, 30, 40, 50, 60])),
    }


class FeatureTests(unittest.TestCase):
    def test_six_formulas_against_manual_calculation(self):
        output = build_features(example_record())
        self.assertEqual(output.columns.tolist(), MODEL_FEATURES)
        self.assertEqual(output.shape, (1, 25))
        expected = [0.0, 1.0, 3.0, 3, 35.0, 0.35]
        np.testing.assert_allclose(output.loc[0, DERIVED_FEATURES].to_numpy(dtype=float), expected)

    def test_single_series_and_batch_match_and_preserve_index(self):
        batch = pd.DataFrame([example_record(), example_record()], index=[101, 907])
        batch.loc[907, "BILL_AMT1"] = 200
        whole = build_features(batch)
        for index in batch.index:
            assert_frame_equal(whole.loc[[index]], build_features(batch.loc[index]), check_dtype=False)
        self.assertEqual(whole.index.tolist(), [101, 907])

    def test_named_record_formats(self):
        record = example_record()
        expected = build_features(record)
        assert_frame_equal(expected, build_features([record]))
        assert_frame_equal(expected, build_features({key: [value] for key, value in record.items()}))

    def test_negative_raw_values_retained_and_utilization_not_capped(self):
        record = example_record()
        output = build_features(record)
        self.assertEqual(output.loc[0, "BILL_AMT1"], -20)
        self.assertEqual(output.loc[0, "PAY_0"], -2)
        record["BILL_AMT1"] = 250
        self.assertEqual(build_features(record).loc[0, "recent_utilization"], 2.5)

    def test_all_nonpositive_bills_use_one_nt_dollar_proxy_floor(self):
        record = example_record()
        for bill in BILL_FEATURES:
            record[bill] = -10
        output = build_features(record)
        self.assertEqual(output.loc[0, "recent_utilization"], 0)
        self.assertEqual(output.loc[0, "avg_utilization"], 0)
        self.assertEqual(output.loc[0, "payment_bill_proxy"], 35)
        for bill in BILL_FEATURES:
            record[bill] = 0
        self.assertEqual(build_features(record).loc[0, "payment_bill_proxy"], 35)

    def test_nonpositive_statuses_have_zero_max_delay_and_count(self):
        record = example_record()
        for status in STATUS_FEATURES:
            record[status] = -1
        output = build_features(record)
        self.assertEqual(output.loc[0, "max_delay"], 0)
        self.assertEqual(output.loc[0, "delay_count"], 0)

    def test_excludes_audit_and_target_fields_and_recomputes_derived(self):
        record = example_record()
        record.update({name: 999 for name in ["ID", "y", "default payment next month", *SENSITIVE_FEATURES]})
        record.update({name: 999 for name in DERIVED_FEATURES})
        output = build_features(record)
        self.assertEqual(output.columns.tolist(), MODEL_FEATURES)
        self.assertEqual(output.loc[0, "avg_payment"], 35)
        self.assertEqual(len(set(output) & {"ID", "y", *SENSITIVE_FEATURES}), 0)

    def test_counterfactual_raw_edit_recomputes_features_without_mutation(self):
        original = pd.DataFrame([example_record()])
        original_copy = original.copy(deep=True)
        before = build_features(original)
        changed = original.copy(deep=True)
        changed.loc[0, "PAY_AMT1"] += 60
        changed.loc[0, "BILL_AMT2"] -= 60
        after = build_features(changed)
        self.assertEqual(after.loc[0, "avg_payment"] - before.loc[0, "avg_payment"], 10)
        self.assertAlmostEqual(after.loc[0, "avg_utilization"], 0.9)
        self.assertAlmostEqual(after.loc[0, "payment_bill_proxy"], 45 / 90)
        assert_frame_equal(original, original_copy)

    def test_missing_required_field_rejected(self):
        record = example_record()
        del record["PAY_0"]
        with self.assertRaisesRegex(ValueError, "Missing required.*PAY_0"):
            build_features(record)

    def test_nonnumeric_missing_or_infinite_field_rejected(self):
        for value in ["not a number", None, np.nan, np.inf, -np.inf]:
            with self.subTest(value=value):
                record = example_record()
                record["PAY_AMT1"] = value
                with self.assertRaises(ValueError):
                    build_features(record)

    def test_invalid_limit_rejected(self):
        for value in [0, -1]:
            record = example_record()
            record["LIMIT_BAL"] = value
            with self.assertRaisesRegex(ValueError, "LIMIT_BAL must be strictly positive"):
                build_features(record)

    def test_empty_typed_batch(self):
        output = build_features(pd.DataFrame(columns=RAW_FINANCIAL_FEATURES))
        self.assertEqual(output.shape, (0, 25))
        self.assertEqual(output.columns.tolist(), MODEL_FEATURES)

    def test_unnamed_array_and_duplicate_columns_rejected(self):
        with self.assertRaises(TypeError):
            build_features(np.zeros((1, 19)))
        frame = pd.DataFrame([example_record()])
        frame.columns = ["LIMIT_BAL"] * len(frame.columns)
        with self.assertRaisesRegex(ValueError, "Duplicate input"):
            build_features(frame)

    def test_transformer_has_no_fitted_statistics_and_same_output(self):
        frame = pd.DataFrame([example_record()])
        transformer = FeatureBuilder()
        self.assertIs(transformer.fit(frame), transformer)
        assert_frame_equal(transformer.transform(frame), build_features(frame))
        assert_frame_equal(transformer.fit_transform(frame), build_features(frame))
        self.assertEqual(transformer.get_params(), {})
        self.assertEqual(transformer.get_feature_names_out().tolist(), MODEL_FEATURES)


if __name__ == "__main__":
    unittest.main()
