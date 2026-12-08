"""Independent small-number checks of the supporting reference experiment.

These fixtures pin mathematical edge cases without consulting real Test data.
They do not use model performance to select experimental parameters.
"""

import unittest

import numpy as np

from scripts.reference_audit import conformal_quantile, policies


DEFAULT_COSTS = {"cost_fn": 5.0, "cost_fp": 1.0, "cost_review": 0.2}
LOW = "LOW_RISK"
REVIEW = "REVIEW"
HIGH = "HIGH_RISK"


class ConformalQuantileTests(unittest.TestCase):
    def test_label_conditioned_scores_and_finite_sample_order_statistic(self):
        # Scores by hand: [.1, .2, .6, .9]. n=4, alpha=.4 gives
        # ceil((4+1)*.6)=3, so the required threshold is .6.
        y = np.array([0, 1, 1, 0])
        probability = np.array([0.1, 0.8, 0.4, 0.9])
        self.assertAlmostEqual(conformal_quantile(y, probability, alpha=0.4), 0.6)

    def test_rank_is_ceiling_not_interpolated_percentile(self):
        y = np.zeros(6, dtype=int)
        probability = np.array([0.1, 0.3, 0.5, 0.6, 0.8, 0.9])
        # ceil(7*.7)=5; an interpolated 70th percentile would be .7.
        self.assertEqual(conformal_quantile(y, probability, alpha=0.3), 0.8)

    def test_rank_equal_to_n_returns_largest_score(self):
        y = np.array([0, 1, 1, 0])
        probability = np.array([0.1, 0.8, 0.4, 0.9])
        self.assertEqual(conformal_quantile(y, probability, alpha=0.2), 0.9)

    def test_rank_exceeding_n_returns_positive_infinity(self):
        threshold = conformal_quantile(
            np.array([0, 1, 1, 0]), np.array([0.1, 0.8, 0.4, 0.9]), alpha=0.1
        )
        self.assertEqual(threshold, float("inf"))

    def test_score_order_and_duplicate_scores_do_not_change_quantile(self):
        y = np.array([0, 1, 0, 1, 0])
        probability = np.array([0.25, 0.75, 0.1, 0.4, 0.25])
        # Sorted scores [.1,.25,.25,.25,.6], k=ceil(6*.6)=4.
        permutation = [4, 2, 0, 3, 1]
        self.assertEqual(conformal_quantile(y, probability, alpha=0.4), 0.25)
        self.assertEqual(
            conformal_quantile(y[permutation], probability[permutation], alpha=0.4),
            0.25,
        )


class PolicyTests(unittest.TestCase):
    def test_s0_half_probability_boundary(self):
        probability = np.array([0, 0.499, 0.5, 0.501, 1])
        self.assertEqual(
            policies(probability, 0.7, DEFAULT_COSTS)["S0"].tolist(),
            [LOW, LOW, HIGH, HIGH, HIGH],
        )

    def test_s1_cost_threshold_and_tie_is_low_risk(self):
        tau = 1 / 6
        probability = np.array([0, np.nextafter(tau, 0), tau, np.nextafter(tau, 1), 1])
        self.assertEqual(
            policies(probability, 0.7, DEFAULT_COSTS)["S1"].tolist(),
            [LOW, LOW, LOW, HIGH, HIGH],
        )

    def test_s2_selects_minimum_of_independently_calculated_costs(self):
        probability = np.array([0, 0.01, 0.039, 0.041, 0.2, 0.5, 0.799, 0.801, 0.9, 1])
        # With FN=5, FP=1, H=.2: low below .04; review between
        # .04 and .8; high above .8 (points here avoid floating ties).
        self.assertEqual(
            policies(probability, 0.7, DEFAULT_COSTS)["S2"].tolist(),
            [LOW, LOW, LOW, REVIEW, REVIEW, REVIEW, REVIEW, HIGH, HIGH, HIGH],
        )

    def test_s2_tie_order_is_low_then_high_then_review(self):
        costs = {"cost_fn": 1.0, "cost_fp": 1.0, "cost_review": 0.25}
        self.assertEqual(
            policies(np.array([0.25, 0.75]), 0.7, costs)["S2"].tolist(),
            [LOW, HIGH],
        )
        costs["cost_review"] = 0.5
        self.assertEqual(policies(np.array([0.5]), 0.7, costs)["S2"].tolist(), [LOW])

    def test_s3_singletons_and_empty_set(self):
        # q=.2: p=.1 gives {0}; p=.5 gives {}; p=.9 gives {1}.
        self.assertEqual(
            policies(np.array([0.1, 0.5, 0.9]), 0.2, DEFAULT_COSTS)["S3"].tolist(),
            [LOW, REVIEW, HIGH],
        )

    def test_s3_two_label_set_goes_to_review(self):
        # q=.75 and p=.5 includes both labels because both scores are .5.
        self.assertEqual(policies(np.array([0.5]), 0.75, DEFAULT_COSTS)["S3"].tolist(), [REVIEW])

    def test_s3_threshold_equality_and_singleton_zero_conflict(self):
        tau = 1 / 6
        probability = np.array([np.nextafter(tau, 0), tau, np.nextafter(tau, 1), 0.25])
        # All four have C={0} for q=.4; only p<=tau is automatic low.
        self.assertEqual(
            policies(probability, 0.4, DEFAULT_COSTS)["S3"].tolist(),
            [LOW, LOW, REVIEW, REVIEW],
        )

    def test_s3_singleton_one_conflict_with_cost_threshold(self):
        costs = {"cost_fn": 1.0, "cost_fp": 9.0, "cost_review": 0.2}
        # tau=.9; p=.8 has C={1} but does not exceed tau.
        self.assertEqual(
            policies(np.array([0.8, 0.9, 0.95]), 0.3, costs)["S3"].tolist(),
            [REVIEW, REVIEW, HIGH],
        )

    def test_s3_set_inclusion_is_inclusive_at_q(self):
        # Exact binary fractions avoid roundoff at the score boundary.
        self.assertEqual(
            policies(np.array([0, 0.75, 1]), 0.25, DEFAULT_COSTS)["S3"].tolist(),
            [LOW, HIGH, HIGH],
        )
        # p=.25: singleton {0}, but still REVIEW because p>tau.
        self.assertEqual(policies(np.array([0.25]), 0.25, DEFAULT_COSTS)["S3"].tolist(), [REVIEW])

    def test_s3_zero_and_infinite_q_edge_cases(self):
        probability = np.array([0, 0.5, 1])
        self.assertEqual(policies(probability, 0, DEFAULT_COSTS)["S3"].tolist(), [LOW, REVIEW, HIGH])
        self.assertEqual(policies(probability, float("inf"), DEFAULT_COSTS)["S3"].tolist(), [REVIEW] * 3)

    def test_invalid_probabilities_raise_before_making_decisions(self):
        for invalid in [[np.nan], [np.inf], [-0.01], [1.01], [[0.1, 0.2]]]:
            with self.subTest(probability=invalid):
                with self.assertRaises(ValueError):
                    policies(invalid, 0.7, DEFAULT_COSTS)


if __name__ == "__main__":
    unittest.main()
