"""Split conformal prediction. Input is P(y=1), never an (n, 2) matrix."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "artifacts/conformal_config.json"


def probabilities_1d(values):
    p = np.asarray(values, dtype=float)
    if p.ndim == 0:
        p = p.reshape(1)
    if p.ndim != 1 or not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("probabilities must be finite P(y=1) values in a 1D array within [0, 1]")
    return p


def labels_1d(values, n):
    y = np.asarray(values)
    if y.ndim == 0:
        y = y.reshape(1)
    if y.ndim != 1 or len(y) != n or not np.all(np.isin(y, [0, 1])):
        raise ValueError("y_true must be a matching 1D array of binary labels 0/1")
    return y.astype(int)


def check_alpha(alpha):
    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1")
    return alpha


class SplitConformal:
    def __init__(self, alpha=0.1):
        self.alpha = check_alpha(alpha)
        self.scores_ = None
        self.metadata = {}

    def fit(self, probabilities, y_true, *, metadata=None):
        """Call ONLY on independent Conf-Cal probabilities from the frozen model."""
        p = probabilities_1d(probabilities)
        y = labels_1d(y_true, len(p))
        if len(p) == 0:
            raise ValueError("Conf-Cal must not be empty")
        self.scores_ = np.sort(np.where(y == 1, 1 - p, p))
        self.metadata = dict(metadata or {})
        return self

    def threshold(self, alpha=None):
        if self.scores_ is None:
            raise RuntimeError("Conformal calibrator is not fitted; supply independent Conf-Cal first")
        a = self.alpha if alpha is None else check_alpha(alpha)
        k = math.ceil((len(self.scores_) + 1) * (1 - a))
        return float(self.scores_[k - 1]) if k <= len(self.scores_) else math.inf

    def predict_set(self, probabilities, alpha=None):
        p = probabilities_1d(probabilities)
        q = self.threshold(alpha)
        return [[y for y, score in ((0, pi), (1, 1 - pi)) if score <= q] for pi in p]

    def save(self, path):
        q = self.threshold()
        payload = {
            "version": 1, "alpha": self.alpha, "n_calibration": len(self.scores_),
            "quantile_rank": math.ceil((len(self.scores_) + 1) * (1 - self.alpha)),
            "q": None if math.isinf(q) else q, "q_is_infinite": math.isinf(q),
            "score_definition": "1-P(y|x)", "sorted_scores": self.scores_.tolist(),
            "metadata": self.metadata,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != 1 or payload.get("score_definition") != "1-P(y|x)":
            raise ValueError("Unsupported conformal config")
        obj = cls(payload["alpha"])
        obj.scores_ = probabilities_1d(payload["sorted_scores"])
        if not len(obj.scores_) or len(obj.scores_) != payload["n_calibration"]:
            raise ValueError("Invalid calibration sample count")
        if np.any(np.diff(obj.scores_) < 0):
            raise ValueError("Calibration scores must be sorted")
        q = obj.threshold()
        if (payload["q_is_infinite"] != math.isinf(q)
                or payload["q"] != (None if math.isinf(q) else q)
                or payload["quantile_rank"] != math.ceil((len(obj.scores_) + 1) * (1 - obj.alpha))):
            raise ValueError("Config threshold disagrees with calibration scores")
        obj.metadata = dict(payload.get("metadata", {}))
        return obj


_default_calibrator = None


def configure_conformal(calibrator=None, *, path=None):
    """Inject a fitted object or load a real saved config once at app startup."""
    global _default_calibrator
    if (calibrator is None) == (path is None):
        raise ValueError("Supply exactly one of calibrator or path")
    obj = SplitConformal.load(path) if path is not None else calibrator
    obj.threshold()
    _default_calibrator = obj
    return obj


def get_calibrator():
    global _default_calibrator
    if _default_calibrator is None:
        if not DEFAULT_CONFIG.exists():
            raise RuntimeError("No real conformal config. Calibrate on Conf-Cal and call configure_conformal().")
        _default_calibrator = SplitConformal.load(DEFAULT_CONFIG)
    return _default_calibrator


def predict_set(probabilities, alpha=0.1):
    return get_calibrator().predict_set(probabilities, alpha)
