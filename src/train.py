"""Two independent CLI stages for the official Member 2 models."""
import argparse
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, log_loss,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src import model
from src.data import load_split
from src.explain import global_importance
from src.features import MODEL_FEATURES, RAW_FINANCIAL_FEATURES, STATUS_FEATURES, build_features

PARAMS = {"main": dict(max_iter=150, max_leaf_nodes=15, learning_rate=0.1, early_stopping=False),
          "rf": dict(n_estimators=100, max_depth=10, n_jobs=2), "lr": dict(max_iter=1000)}
METRICS = "results/model_metrics.csv"
ABLATION = "results/member2/feature_ablation_validation.csv"
IMPORTANCE = "results/member2/permutation_importance_validation.csv"
FIG = "results/figures/model_"


def make_base(alias):
    params = dict(PARAMS[alias], random_state=42)
    if alias == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(**params))
    if alias == "rf":
        return RandomForestClassifier(**params)
    return HistGradientBoostingClassifier(**params)


def metrics(y, p):
    label = p >= 0.5
    return dict(roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
                precision=precision_score(y, label, zero_division=0),
                recall=recall_score(y, label, zero_division=0), f1=f1_score(y, label, zero_division=0),
                brier_score=brier_score_loss(y, p), log_loss=log_loss(y, p))


def row(split, alias, columns, state, y, p):
    return dict(split=split, model=model.FAMILIES[alias], features=len(columns),
                calibration=state, n=len(y), **metrics(y, p))


def calibration(estimator, x, y):
    calibrated = CalibratedClassifierCV(FrozenEstimator(estimator), method="sigmoid")
    return calibrated.fit(x, y)


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train_outputs(root, stage):
    tr, pc, va = [load_split(name, root=root) for name in ("train", "prob_cal", "validation")]
    xt, xp, xv = map(build_features, (tr, pc, va))
    validation, ablation = [], []
    refs = xt[RAW_FINANCIAL_FEATURES].median().to_dict()
    refs.update(xt[STATUS_FEATURES].quantile(.5, interpolation="lower").to_dict())
    for alias in model.FAMILIES:
        for cols in (RAW_FINANCIAL_FEATURES, MODEL_FEATURES):
            base = make_base(alias).fit(xt[cols], tr.y)
            raw_p = model.probability(base, xv[cols])
            result = row("validation", alias, cols, "base", va.y, raw_p)
            ablation.append(result)
            if cols == RAW_FINANCIAL_FEATURES:
                continue
            validation.append(result)
            predictor = base
            if alias != "rf":
                predictor = calibration(base, xp, pc.y)
                validation.append(row("validation", alias, cols, "sigmoid", va.y,
                                      model.probability(predictor, xv)))
            bundle = dict(version=1, family=model.FAMILIES[alias], features=cols,
                          positive_class=1, base=base, model=predictor)
            if alias == "main":
                bundle["references"] = refs
                importance = global_importance(predictor, xv, va.y)
                importance.to_csv(stage / IMPORTANCE, index=False)
                top = importance.head(10).iloc[::-1]
                fig, ax = plt.subplots(figsize=(8, 5))
                ax.barh(top.feature, top.mean_auc_drop, xerr=top.std_auc_drop)
                ax.set(xlabel="Decrease in Validation ROC-AUC (mean ± 1 SD)", title="HGB permutation importance")
                save_figure(fig, stage / (FIG + "feature_importance.png"))
            path = stage / model.artifact(alias)
            joblib.dump(bundle, path, compress=3)
            restored = joblib.load(path)
            for key in ("base", "model"):
                np.testing.assert_allclose(model.probability(restored[key], xv),
                                           model.probability(bundle[key], xv), rtol=0, atol=1e-14)
    pd.DataFrame(validation).to_csv(stage / METRICS, index=False)
    pd.DataFrame(ablation).to_csv(stage / ABLATION, index=False)


def development(root=model.ROOT):
    packages = model.environment((root / "requirements.lock.txt").read_text())
    paths = [model.artifact(k) for k in model.FAMILIES] + [
        METRICS, ABLATION, IMPORTANCE, FIG + "feature_importance.png", model.FREEZE]
    with TemporaryDirectory(dir=root) as tmp, threadpool_limits(limits=2):
        stage = Path(tmp)
        for relative in paths:
            if (root / relative).exists():
                raise FileExistsError(root / relative)
            (stage / relative).parent.mkdir(parents=True, exist_ok=True)
        hashes = {k: model.digest(root / k) for k in model.SOURCES}
        train_outputs(root, stage)
        for k in model.SOURCES:
            if model.digest(root / k) != hashes[k]:
                raise ValueError(f"Source hash changed during training: {k}")
        hashes.update({model.artifact(k): model.digest(stage / model.artifact(k)) for k in model.FAMILIES})
        record = dict(version=1, frozen_at=datetime.now(timezone.utc).isoformat(),
                      python=platform.python_version(), packages=packages, sha256=hashes,
                      parameters=PARAMS, seed=42, threshold=.5, features=MODEL_FEATURES,
                      calibration="FrozenEstimator sigmoid on prob_cal for main and lr",
                      validation_metrics_sha256=model.digest(stage / METRICS))
        (stage / model.FREEZE).write_text(json.dumps(record, indent=2) + "\n")
        published = []
        try:
            for relative in paths:
                dest = root / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.link(stage / relative, dest)
                published.append(dest)
        except BaseException:
            for dest in reversed(published):
                dest.unlink()
            raise


def final_curves(stage, labels, predictions):
    for kind in ("roc", "pr", "calibration"):
        fig, ax = plt.subplots()
        for (alias, state), p in predictions.items():
            label = f"{model.FAMILIES[alias]} ({state})"
            if kind == "calibration":
                if alias != "main":
                    continue
                y, x = calibration_curve(labels, p, n_bins=10, strategy="uniform")
            else:
                if alias != "rf" and state == "base":
                    continue
                if kind == "roc":
                    x, y, _ = roc_curve(labels, p)
                else:
                    y, x, _ = precision_recall_curve(labels, p)
            ax.plot(x, y, label=label)
        if kind == "calibration":
            ax.plot([0, 1], [0, 1], "--", color="gray")
        xlab, ylab = {"roc": ("False positive rate", "True positive rate"),
                      "pr": ("Recall", "Precision"),
                      "calibration": ("Mean predicted probability", "Observed default rate")}[kind]
        ax.set(xlabel=xlab, ylabel=ylab, title=f"Test {kind.upper()} curve")
        ax.legend()
        save_figure(fig, stage / f"{kind}_curve.png")


def final_test(root=model.ROOT):
    record = model.verified_record(root)
    bundles = {alias: model.load_bundle(alias, root) for alias in model.FAMILIES}
    path = root / METRICS
    initial = path.read_bytes()
    # Retain the exact development CSV bytes as the prefix on every execution.
    validation = b"".join(line for i, line in enumerate(initial.splitlines(keepends=True))
                          if i == 0 or line.startswith(b"validation,"))
    import hashlib
    if hashlib.sha256(validation).hexdigest() != record["validation_metrics_sha256"]:
        raise ValueError("Validation metrics hash mismatch")
    with TemporaryDirectory(dir=root) as tmp, threadpool_limits(limits=2):
        stage = Path(tmp)
        test = load_split("test", root=root)
        x = build_features(test)
        rows, predictions = [], {}
        for alias, bundle in bundles.items():
            variants = {"base": bundle["base"]}
            if alias != "rf":
                variants["sigmoid"] = bundle["model"]
            for state, estimator in variants.items():
                p = model.probability(estimator, x)
                predictions[alias, state] = p
                rows.append(row("test", alias, x.columns, state, test.y, p))
        combined = validation + pd.DataFrame(rows).to_csv(index=False, header=False).encode()
        if initial not in (validation, combined):
            raise ValueError("Conflicting prior Test metrics")
        final_curves(stage, test.y, predictions)
        for image in stage.glob("*.png"):
            dest = root / (FIG + image.name)
            if dest.exists() and dest.read_bytes() != image.read_bytes():
                raise FileExistsError(dest)
        for image in stage.glob("*.png"):
            dest = root / (FIG + image.name)
            if not dest.exists():
                os.link(image, dest)
        (stage / "metrics.csv").write_bytes(combined)
        os.replace(stage / "metrics.csv", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("development", "final-test"), required=True)
    args = parser.parse_args()
    if args.stage == "development":
        development()
    else:
        final_test()
