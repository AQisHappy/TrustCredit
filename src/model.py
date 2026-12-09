"""Verified, lazy access to the official Member 2 probability models."""
import hashlib
import json
import sys
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np

from src.features import MODEL_FEATURES, build_features

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = {"main": "HGB", "lr": "LR", "rf": "RF"}
FREEZE = "artifacts/member2_freeze.json"
SOURCES = ["src/model.py", "src/train.py", "src/explain.py", "src/features.py",
           "data/processed/split_manifest.json", "requirements.lock.txt"]


def artifact(alias):
    return f"artifacts/{alias}_model.joblib"


def protected_paths():
    return SOURCES + [artifact(alias) for alias in FAMILIES]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=96)
def _file_hash(path, identity):
    return digest(path)


@lru_cache(maxsize=8)
def environment(lock_text):
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("TrustCredit requires Python 3.11")
    packages = {}
    for line in lock_text.splitlines():
        name, pinned = line.split("==")
        installed = version(name)
        if installed != pinned:
            raise RuntimeError(f"{name} requires {pinned}, found {installed}")
        packages[name] = installed
    return packages


def verified_record(root):
    record = json.loads((root / FREEZE).read_text())
    if record["version"] != 1 or set(record["sha256"]) != set(protected_paths()):
        raise ValueError("Invalid Member 2 freeze record")
    for relative in protected_paths():
        path = root / relative
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns, stat.st_mtime_ns)
        if _file_hash(path, identity) != record["sha256"][relative]:
            raise ValueError(f"Frozen hash mismatch for {relative}")
    if environment((root / "requirements.lock.txt").read_text()) != record["packages"]:
        raise ValueError("Frozen environment mismatch")
    return record


@lru_cache(maxsize=6)
def _read_bundle(path, expected, alias):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Frozen hash mismatch for {path.name}")
        stream.seek(0)
        bundle = joblib.load(stream)
    if (bundle["version"], bundle["family"], bundle["features"], bundle["positive_class"]) != (
            1, FAMILIES[alias], MODEL_FEATURES, 1):
        raise ValueError(f"Incompatible bundle {path.name}")
    return bundle


def load_bundle(alias, root):
    record = verified_record(root)
    path = artifact(alias)
    return _read_bundle(root / path, record["sha256"][path], alias)


def probability(estimator, features):
    index = list(estimator.classes_).index(1)
    p = estimator.predict_proba(features)[:, index]
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid predicted default probability")
    return p


def predict_risk(X_raw, model_name="main") -> np.ndarray:
    """Return calibrated P(y=1), in raw input row order, including singletons."""
    if model_name not in ("main", "lr"):
        raise ValueError("model_name must be 'main' or 'lr'")
    features = build_features(X_raw)
    if features.empty:
        raise ValueError("Expected at least one customer")
    return probability(load_bundle(model_name, ROOT)["model"], features)
