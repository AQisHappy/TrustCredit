"""Run from project root: python -m scripts.run_experiments --demo."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.decision import Costs, DecisionEngine, STRATEGIES
from src.uncertainty import SplitConformal, probabilities_1d, labels_1d

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config/member3_experiment.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_predictions(path, split):
    frame = pd.read_csv(path, dtype={"sample_id": str, "model_id": str, "split": str})
    required = {"sample_id", "y_true", "probability", "model_id", "split"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{path}: missing columns {sorted(required - set(frame.columns))}")
    if frame.empty or frame[list(required)].isna().any().any():
        raise ValueError(f"{path}: empty data or missing values")
    if frame.sample_id.str.strip().eq("").any() or frame.sample_id.duplicated().any():
        raise ValueError(f"{path}: sample_id must be nonempty and unique")
    if frame.model_id.nunique() != 1 or frame.model_id.iloc[0].strip() == "":
        raise ValueError(f"{path}: require one nonempty frozen model_id")
    if not frame.split.eq(split).all():
        raise ValueError(f"{path}: split must be {split}")
    probabilities_1d(frame.probability)
    labels_1d(frame.y_true, len(frame))
    return frame


def make_demo(seed):
    """Two independently generated synthetic splits; NOT credit dataset results."""
    rng = np.random.default_rng(seed)
    def draw(n, split):
        p = rng.beta(1.2, 4.0, n)
        return pd.DataFrame({"sample_id": [f"DEMO_{split}_{i}" for i in range(n)],
                             "y_true": rng.binomial(1, p), "probability": p,
                             "model_id": "SYNTHETIC_NO_TRAINED_MODEL", "split": split})
    return draw(3000, "conf_cal"), draw(3000, "demo")


def plot_outputs(comparison, sensitivity, output, demo, source=None):
    figdir = output / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    prefix = "SYNTHETIC DEMO | " if demo else ("REFERENCE VALIDATION | " if source == "member1_reference_validation" else "")
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.bar(comparison.strategy, comparison.total_loss, color=["#697386", "#2962A3", "#3C9684", "#B17A36"])
    ax.set(xlabel="Decision strategy", ylabel="Total normalized cost points", title=prefix + "Financial loss comparison")
    fig.savefig(figdir / "financial_loss.png", dpi=170)
    plt.close(fig)

    trade = sensitivity[(sensitivity.experiment == "alpha") & (sensitivity.strategy == "S3")].sort_values("alpha")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    axes[0].plot(trade.alpha, trade.coverage, "o-", label="Empirical coverage")
    axes[0].plot(trade.alpha, trade.review_rate, "s-", label="Review rate")
    axes[0].plot(trade.alpha, 1 - trade.alpha, "--", label="Nominal coverage")
    axes[0].set(xlabel="Alpha", ylabel="Proportion", ylim=(0, 1.04))
    axes[0].legend(fontsize=8)
    axes[1].plot(trade.alpha, trade.average_loss, "o-", color="#B17A36")
    axes[1].set(xlabel="Alpha", ylabel="Average cost points")
    fig.suptitle(prefix + "S3 coverage, review and loss")
    fig.savefig(figdir / "coverage_review.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    sub = sensitivity[(sensitivity.experiment == "review_error")]
    for strategy in STRATEGIES:
        part = sub[sub.strategy == strategy].sort_values("review_error")
        ax.plot(part.review_error, part.average_loss, "o-", label=strategy)
    ax.set(xlabel="Symmetric reviewer error probability", ylabel="Average expected cost points",
           title=prefix + "Reviewer error sensitivity")
    ax.legend()
    fig.savefig(figdir / "review_error.png", dpi=170)
    plt.close(fig)


def run(conf, evaluation, output, config, *, demo, metadata, calibrator=None,
        persist_production_calibrator=True):
    output.mkdir(parents=True, exist_ok=True)
    if calibrator is None:
        calibrator = SplitConformal(config["alpha"]).fit(conf.probability, conf.y_true, metadata=metadata)
    elif calibrator.alpha != config["alpha"]:
        raise ValueError("Frozen calibrator alpha differs from experiment configuration")
    base = Costs(**{k: config[k] for k in ("c_fn", "c_fp", "c_review", "review_error")})
    source = "synthetic_demo" if demo else metadata.get("source", metadata["evaluation_split"])

    def evaluate(costs, alpha):
        engine = DecisionEngine(calibrator, costs, alpha)
        return [dict(engine.evaluate_policy(evaluation.y_true, evaluation.probability, s),
                     **asdict(costs), alpha=alpha, source=source) for s in STRATEGIES]

    comparison = pd.DataFrame(evaluate(base, config["alpha"]))
    rows = []
    # Complete 3 x 3 factorial; c_fp fixed at 1 for ratio interpretation.
    for ratio in config["sensitivity_fn_fp_ratios"]:
        for ch in config["sensitivity_review_costs"]:
            rows.extend(dict(r, experiment="cost") for r in evaluate(Costs(ratio, 1, ch, 0), config["alpha"]))
    for alpha in config["sensitivity_alphas"]:
        rows.extend(dict(r, experiment="alpha") for r in evaluate(base, alpha))
    for error in config["sensitivity_review_errors"]:
        c = Costs(base.c_fn, base.c_fp, base.c_review, error)
        rows.extend(dict(r, experiment="review_error") for r in evaluate(c, config["alpha"]))
    sensitivity = pd.DataFrame(rows)
    comparison.to_csv(output / "decision_comparison.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    sensitivity.to_csv(output / "sensitivity_analysis.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    engine = DecisionEngine(calibrator, base, config["alpha"])
    decisions = []
    for strategy in STRATEGIES:
        out = engine.decide(evaluation.probability, strategy)
        out.insert(0, "sample_id", evaluation.sample_id.to_numpy())
        out.insert(1, "ID", evaluation.sample_id.to_numpy())
        out.insert(2, "y_true", evaluation.y_true.to_numpy())
        out["prediction_set"] = out.prediction_set.map(json.dumps)
        out["strategy"] = strategy
        out["source"] = source
        out["model"] = metadata["model_id"]
        decisions.append(out)
    pd.concat(decisions, ignore_index=True).to_csv(output / "customer_decisions.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    calibrator.save(output / "conformal_config.json")
    if persist_production_calibrator and not demo and metadata["evaluation_split"] == "test":
        calibrator.save(ROOT / "artifacts/conformal_config.json")
    plot_outputs(comparison, sensitivity, output, demo, source)
    manifest = {
        **metadata, "source": source, "config": config, "calibration_n": len(calibrator.scores_),
        "evaluation_n": len(evaluation), "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__,
        "config_sha256": digest(CONFIG_PATH),
        "review_error_model": "Symmetric true-label flip; expected loss, not random draws. S2 adapts its expected review cost.",
        "sensitivity_rows": len(sensitivity),
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    if demo:
        (output / "SYNTHETIC_DEMO_ONLY.txt").write_text("全部输入为随机模拟概率和标签。仅用于工程验证，不得用作真实信用数据的实验结论。\n", encoding="utf-8", newline="\n")
    print(comparison[["strategy", "total_loss", "review_rate", "coverage"]].to_string(index=False))
    print(f"Saved {len(comparison)} comparison rows and {len(sensitivity)} sensitivity rows to {output}")
    return comparison, sensitivity


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--conf-cal", type=Path)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--confirm-model-frozen", action="store_true", help="Attest model and primary parameters were frozen before test access")
    args = parser.parse_args(argv)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if args.demo:
        if args.conf_cal or args.evaluation:
            parser.error("--demo cannot be mixed with real input files")
        conf, evaluation = make_demo(config["seed"])
        output = ROOT / "results/demo"
        metadata = {"model_id": "SYNTHETIC_NO_TRAINED_MODEL", "evaluation_split": "demo", "seed": config["seed"]}
    else:
        if not args.conf_cal or not args.evaluation:
            parser.error("Supply both --conf-cal and --evaluation, or use --demo")
        if args.split == "test" and not args.confirm_model_frozen:
            parser.error("Final test requires --confirm-model-frozen after the team freezes the model and settings")
        conf = read_predictions(args.conf_cal, "conf_cal")
        evaluation = read_predictions(args.evaluation, args.split)
        if set(conf.sample_id) & set(evaluation.sample_id):
            raise ValueError("Conf-Cal and evaluation sample IDs overlap")
        if conf.model_id.iloc[0] != evaluation.model_id.iloc[0]:
            raise ValueError("Conf-Cal and evaluation must use the same frozen model")
        metadata = {"model_id": conf.model_id.iloc[0], "evaluation_split": args.split,
                    "conf_cal_sha256": digest(args.conf_cal), "evaluation_sha256": digest(args.evaluation),
                    "model_frozen_attested": args.confirm_model_frozen}
        output = ROOT / "results" if args.split == "test" else ROOT / "results/validation"
    run(conf, evaluation, output, config, demo=args.demo, metadata=metadata)


if __name__ == "__main__":
    main()
