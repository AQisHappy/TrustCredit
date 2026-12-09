import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from scripts.run_experiments import read_predictions, main as experiments_main
from src.decision import Costs, DecisionEngine, LOW_RISK, REVIEW, HIGH_RISK, decide, evaluate_policy
from src.uncertainty import SplitConformal, configure_conformal, predict_set, probabilities_1d


def calibrated(q):
    # Nine equal y=0 scores make q exactly known at alpha=.1.
    return SplitConformal().fit([q] * 9, [0] * 9)


class ConformalTests(unittest.TestCase):
    def test_order_statistic_uses_finite_sample_rank(self):
        c = SplitConformal(.2).fit([.9, .1, .8, .2, .7, .3, .6, .4, .5], [0] * 9)
        self.assertEqual(c.threshold(), .8)  # ceil(10*.8)=8, 1-based

    def test_true_class_score(self):
        c = SplitConformal(.5).fit([.1, .9], [0, 1])
        np.testing.assert_allclose(c.scores_, [.1, .1])

    def test_rank_exceeds_n_infinity(self):
        c = SplitConformal(.1).fit([.1], [0])
        self.assertTrue(math.isinf(c.threshold()))
        self.assertEqual(c.predict_set([0, .5, 1]), [[0, 1]] * 3)

    def test_empty_and_singleton_sets(self):
        self.assertEqual(calibrated(.2).predict_set([0, .2, .5, 1]), [[0], [0], [], [1]])

    def test_double_set_and_boundary_inclusion(self):
        self.assertEqual(calibrated(.75).predict_set([.25, .5, .75]), [[0, 1]] * 3)

    def test_alpha_changes_threshold_without_refitting(self):
        c = SplitConformal().fit(np.arange(1, 10) / 10, [0] * 9)
        np.testing.assert_allclose([c.threshold(.1), c.threshold(.2)], [.9, .8])

    def test_unfitted_rejected(self):
        with self.assertRaises(RuntimeError):
            SplitConformal().predict_set([.2])

    def test_invalid_probabilities(self):
        for p in ([np.nan], [np.inf], [-.1], [1.1], [[.2, .8]]):
            with self.subTest(p=p), self.assertRaises(ValueError):
                probabilities_1d(p)

    def test_invalid_alpha(self):
        for a in (0, 1, -.1, np.nan, np.inf):
            with self.subTest(a=a), self.assertRaises(ValueError):
                SplitConformal(a)

    def test_invalid_labels_and_empty_calibration(self):
        for p, y in (([], []), ([.1], [2]), ([.1], [0, 1]), ([.1], [np.nan])):
            with self.subTest(y=y), self.assertRaises(ValueError):
                SplitConformal().fit(p, y)

    def test_scalar_and_empty_prediction(self):
        c = calibrated(.2)
        self.assertEqual(c.predict_set(.1), [[0]])
        self.assertEqual(c.predict_set([]), [])

    def test_json_roundtrip_finite_and_infinite(self):
        with tempfile.TemporaryDirectory() as tmp:
            for c in (calibrated(.2), SplitConformal().fit([.1], [0])):
                path = Path(tmp) / "config.json"
                c.save(path)
                text = path.read_text(encoding="utf-8")
                self.assertNotIn("Infinity", text)
                loaded = SplitConformal.load(path)
                self.assertEqual(loaded.predict_set([0, .5, 1]), c.predict_set([0, .5, 1]))

    def test_tampered_config_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            calibrated(.2).save(path)
            payload = json.loads(path.read_text())
            payload["q"] = .99
            path.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                SplitConformal.load(path)


class DecisionTests(unittest.TestCase):
    def test_s0_boundary(self):
        self.assertEqual(DecisionEngine().decide([.49, .5], "S0").decision.tolist(), [LOW_RISK, HIGH_RISK])

    def test_s1_theoretical_threshold(self):
        engine = DecisionEngine()
        self.assertAlmostEqual(engine.costs.threshold, 1 / 6)
        self.assertEqual(engine.decide([1 / 6, .17], "S1").decision.tolist(), [LOW_RISK, HIGH_RISK])

    def test_s2_expected_cost_regions(self):
        self.assertEqual(DecisionEngine().decide([.01, .1, .5, .95], "S2").decision.tolist(),
                         [LOW_RISK, REVIEW, REVIEW, HIGH_RISK])

    def test_s2_exact_tie_matches_upstream(self):
        engine = DecisionEngine(costs=Costs(1, 1, .25))
        self.assertEqual(engine.decide([.25, .75], "S2").decision.tolist(), [LOW_RISK, HIGH_RISK])

    def test_s3_singletons_must_agree_with_cost_threshold(self):
        engine = DecisionEngine(calibrated(.3))
        self.assertEqual(engine.decide([.1, .2, .5, .9], "S3").decision.tolist(),
                         [LOW_RISK, REVIEW, REVIEW, HIGH_RISK])

    def test_s3_double_set_is_review(self):
        self.assertEqual(DecisionEngine(calibrated(.75)).decide([.5]).decision.tolist(), [REVIEW])

    def test_s3_requires_calibration(self):
        with self.assertRaises(RuntimeError):
            DecisionEngine().decide([.1])

    def test_realized_loss_hand_calculation(self):
        # One missed defaulter, one falsely flagged nondefaulter, two correct.
        m = DecisionEngine().evaluate_policy([1, 0, 0, 1], [.1, .9, .1, .9], "S0")
        self.assertEqual(m["total_loss"], 6)
        self.assertEqual(m["average_loss"], 1.5)
        self.assertEqual(m["false_low_rate"], .5)
        self.assertEqual(m["false_high_rate"], .5)
        self.assertEqual(m["automatic_accuracy"], .5)

    def test_review_error_expected_loss(self):
        c = Costs(5, 1, .2, .1)
        m = DecisionEngine(calibrated(.75), c).evaluate_policy([1, 0], [.5, .5], "S3")
        self.assertAlmostEqual(m["total_loss"], 1.)  # .4 + .1*(5+1)
        self.assertAlmostEqual(m["review_error_loss"], .6)
        self.assertTrue(math.isnan(m["automatic_accuracy"]))

    def test_s2_reviewer_error_changes_expected_decision(self):
        p = [.1]
        self.assertEqual(DecisionEngine(costs=Costs(review_error=0)).decide(p, "S2").decision.iloc[0], REVIEW)
        self.assertEqual(DecisionEngine(costs=Costs(review_error=.5)).decide(p, "S2").decision.iloc[0], LOW_RISK)

    def test_absent_class_denominator_is_nan(self):
        m = DecisionEngine().evaluate_policy([0, 0], [.1, .9], "S0")
        self.assertTrue(math.isnan(m["false_low_rate"]))

    def test_coverage_and_set_size(self):
        m = DecisionEngine(calibrated(.2)).evaluate_policy([0, 1, 1], [.1, .9, .5], "S3")
        self.assertAlmostEqual(m["coverage"], 2 / 3)
        self.assertAlmostEqual(m["average_set_size"], 2 / 3)
        self.assertAlmostEqual(m["empty_set_rate"], 1 / 3)

    def test_invalid_costs_strategy_and_empty_evaluation(self):
        for kwargs in ({"c_fn": 0}, {"c_fp": -1}, {"c_review": -.1}, {"review_error": 1.1}, {"c_review": np.nan}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Costs(**kwargs)
        with self.assertRaises(ValueError):
            DecisionEngine().decide([.1], "UNKNOWN")
        with self.assertRaises(ValueError):
            DecisionEngine().evaluate_policy([], [], "S0")

    def test_module_level_contract(self):
        configure_conformal(calibrated(.2))
        self.assertEqual(predict_set([.1]), [[0]])
        self.assertEqual(decide([.1]).decision.iloc[0], LOW_RISK)
        self.assertEqual(evaluate_policy([0], [.1], "S3")["n"], 1)

    def test_s2_minimizes_bayes_expected_loss_on_dense_grid(self):
        p = np.linspace(0, 1, 10001)
        for error in (0, .05, .1):
            c = Costs(review_error=error)
            choices = DecisionEngine(costs=c).decide(p, "S2").decision.to_numpy()
            risks = np.stack([5 * p, 1 - p, .2 + error * (5 * p + 1 - p)])
            selected = np.where(choices == LOW_RISK, risks[0], np.where(choices == HIGH_RISK, risks[1], risks[2]))
            np.testing.assert_allclose(selected, risks.min(axis=0))


class ExperimentInputTests(unittest.TestCase):
    def test_prediction_contract_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.csv"
            frame = pd.DataFrame({"sample_id": ["001", "002"], "y_true": [0, 1], "probability": [.1, .9],
                                  "model_id": "hash1", "split": "conf_cal"})
            frame.to_csv(path, index=False)
            self.assertEqual(read_predictions(path, "conf_cal").sample_id.iloc[0], "001")
            with self.assertRaises(ValueError):
                read_predictions(path, "test")
            frame.loc[1, "sample_id"] = "001"
            frame.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                read_predictions(path, "conf_cal")

    def test_final_test_guard(self):
        with self.assertRaises(SystemExit):
            experiments_main(["--conf-cal", "missing1.csv", "--evaluation", "missing2.csv", "--split", "test"])


if __name__ == "__main__":
    unittest.main()
