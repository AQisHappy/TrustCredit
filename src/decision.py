"""Cost-sensitive policies and reproducible expected realized loss."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from .uncertainty import get_calibrator, probabilities_1d, labels_1d

LOW_RISK = "LOW_RISK"
REVIEW = "REVIEW"
HIGH_RISK = "HIGH_RISK"
STRATEGIES = ("S0", "S1", "S2", "S3")


@dataclass(frozen=True)
class Costs:
    c_fn: float = 5.0
    c_fp: float = 1.0
    c_review: float = 0.2
    review_error: float = 0.0

    def __post_init__(self):
        vals = (self.c_fn, self.c_fp, self.c_review, self.review_error)
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("Costs must be finite")
        if self.c_fn <= 0 or self.c_fp <= 0 or self.c_review < 0:
            raise ValueError("c_fn/c_fp must be positive; c_review must be nonnegative")
        if not 0 <= self.review_error <= 1:
            raise ValueError("review_error must lie within [0, 1]")

    @property
    def threshold(self):
        return self.c_fp / (self.c_fn + self.c_fp)


class DecisionEngine:
    def __init__(self, calibrator=None, costs=None, alpha=None):
        self.calibrator = calibrator
        self.costs = costs or Costs()
        self.alpha = alpha

    def decide(self, probabilities, strategy="S3"):
        p = probabilities_1d(probabilities)
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        c = self.costs
        sets = self.calibrator.predict_set(p, self.alpha) if self.calibrator is not None else [None] * len(p)
        if strategy == "S0":
            labels = np.where(p >= 0.5, HIGH_RISK, LOW_RISK)
        elif strategy == "S1":
            labels = np.where(p <= c.threshold, LOW_RISK, HIGH_RISK)
        elif strategy == "S2":
            # Symmetric reviewer label-flip assumption. Tie order matches member 1 reference: LOW, HIGH, REVIEW.
            review = c.c_review + c.review_error * (c.c_fn * p + c.c_fp * (1 - p))
            risks = np.column_stack([c.c_fn * p, c.c_fp * (1 - p), review])
            labels = np.array([LOW_RISK, HIGH_RISK, REVIEW])[np.argmin(risks, axis=1)]
        else:
            if self.calibrator is None:
                raise RuntimeError("S3 requires a fitted independent Conf-Cal calibrator")
            labels = np.full(len(p), REVIEW, dtype=object)
            for i, s in enumerate(sets):
                if s == [0] and p[i] <= c.threshold:
                    labels[i] = LOW_RISK
                elif s == [1] and p[i] > c.threshold:
                    labels[i] = HIGH_RISK
        return pd.DataFrame({"probability": p, "prediction_set": sets, "decision": labels})

    def evaluate_policy(self, y_true, probabilities, strategy="S3"):
        out = self.decide(probabilities, strategy)
        y = labels_1d(y_true, len(out))
        if not len(y):
            raise ValueError("Evaluation set must not be empty")
        low = out.decision.to_numpy() == LOW_RISK
        high = out.decision.to_numpy() == HIGH_RISK
        review = out.decision.to_numpy() == REVIEW
        positive, negative = y == 1, y == 0
        fn = int(np.sum(low & positive))
        fp = int(np.sum(high & negative))
        c = self.costs
        review_loss = c.c_review * np.sum(review)
        review_error_loss = c.review_error * (c.c_fn * np.sum(review & positive) + c.c_fp * np.sum(review & negative))
        total = float(c.c_fn * fn + c.c_fp * fp + review_loss + review_error_loss)

        def ratio(num, den):
            return float(num / den) if den else float("nan")

        result = {
            "strategy": strategy, "n": len(y), "total_loss": total,
            "average_loss": total / len(y), "false_low_count": fn, "false_high_count": fp,
            "false_low_rate": ratio(fn, np.sum(positive)),
            "false_high_rate": ratio(fp, np.sum(negative)),
            "n_default": int(np.sum(positive)), "n_nondefault": int(np.sum(negative)),
            "review_count": int(np.sum(review)), "review_rate": float(np.mean(review)),
            "low_risk_rate": float(np.mean(low)), "high_risk_rate": float(np.mean(high)),
            "automatic_count": int(np.sum(~review)),
            "automatic_accuracy": ratio(np.sum((low & negative) | (high & positive)), np.sum(~review)),
            "review_cost_loss": float(review_loss), "review_error_loss": float(review_error_loss),
            "coverage": float("nan"), "average_set_size": float("nan"),
            "empty_set_rate": float("nan"), "double_set_rate": float("nan"),
        }
        if self.calibrator is not None:
            sets = out.prediction_set.tolist()
            result.update(coverage=float(np.mean([int(yi) in s for yi, s in zip(y, sets)])),
                          average_set_size=float(np.mean([len(s) for s in sets])),
                          empty_set_rate=float(np.mean([len(s) == 0 for s in sets])),
                          double_set_rate=float(np.mean([len(s) == 2 for s in sets])))
        return result


def decide(probabilities, strategy="S3", *, calibrator=None, costs=None, alpha=0.1):
    return DecisionEngine(calibrator if calibrator is not None else get_calibrator(), costs, alpha).decide(probabilities, strategy)


def evaluate_policy(y_true, probabilities, strategy="S3", *, calibrator=None, costs=None, alpha=0.1):
    return DecisionEngine(calibrator if calibrator is not None else get_calibrator(), costs, alpha).evaluate_policy(y_true, probabilities, strategy)


def policy_table(ids, probabilities, *, calibrator, costs=None, alpha=0.1,
                 source="team_final", model="main"):
    """All policies, one row per (ID, strategy), ready for member 1's audit."""
    p = probabilities_1d(probabilities)
    ids = pd.Series(ids).reset_index(drop=True)
    if len(ids) != len(p) or ids.isna().any() or ids.duplicated().any():
        raise ValueError("IDs must match probabilities and be unique/nonmissing")
    engine = DecisionEngine(calibrator, costs, alpha)
    tables = []
    for strategy in STRATEGIES:
        table = engine.decide(p, strategy)
        table.insert(0, "ID", ids.to_numpy())
        table["strategy"] = strategy
        table["source"] = source
        table["model"] = model
        tables.append(table)
    return pd.concat(tables, ignore_index=True)
