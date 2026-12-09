"""Member 3 official workflow: freeze on Conf-Cal/Validation, then evaluate Test.

Run --stage freeze BEFORE --stage final. Uses member 2 artifacts unchanged.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import pandas as pd
from threadpoolctl import threadpool_limits

from src.data import load_split
from src.model import verified_record, predict_risk
from src.uncertainty import SplitConformal
from src.decision import policy_table
from src.fairness import audit_fairness, summarize_gaps
from scripts.run_experiments import run, digest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "config/member3_experiment.json"
FREEZE = "artifacts/member3_freeze.json"
CALIBRATOR = "artifacts/conformal_config.json"
POLICY_FILES = ["src/uncertainty.py", "src/decision.py", "scripts/run_experiments.py",
                "scripts/member3_pipeline.py", CONFIG, "src/data.py", "src/fairness.py"]


def now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def git_state(root):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True)
    return {"commit": commit, "clean": not bool(status), "status": status.splitlines()}


def prediction_frame(data, split, model_id):
    p = predict_risk(data, model_name="main")
    return pd.DataFrame({"sample_id": data.ID.to_numpy(), "y_true": data.y.to_numpy(),
                         "probability": p, "model_id": model_id, "split": split})


def freeze(root=ROOT):
    if (root / FREEZE).exists():
        raise RuntimeError("A policy freeze already exists. Verify it or archive the run; do not refreeze on Test results.")
    model_record = verified_record(root)
    state = git_state(root)
    if not state["clean"]:
        raise RuntimeError("Commit implementation and tests before freezing the official policy")
    config = json.loads((root / CONFIG).read_text(encoding="utf-8"))
    model_id = "member2_main_" + model_record["sha256"]["artifacts/main_model.joblib"]
    cc, va = load_split("conf_cal", root), load_split("validation", root)
    if set(cc.ID) & set(va.ID):
        raise ValueError("Conf-Cal/Validation IDs overlap")
    conf = prediction_frame(cc, "conf_cal", model_id)
    evaluation = prediction_frame(va, "validation", model_id)
    metadata = {"model_id": model_id, "source": "team_validation", "evaluation_split": "validation",
                "model_freeze_sha256": digest(root / "artifacts/member2_freeze.json"),
                "conf_cal_sha256": digest(root / "data/processed/conf_cal.csv"),
                "evaluation_sha256": digest(root / "data/processed/validation.csv")}
    cal = SplitConformal(config["alpha"]).fit(conf.probability, conf.y_true,
                                              metadata={**metadata, "role": "official_Conf-Cal_only"})
    cal.save(root / CALIBRATOR)
    run(conf, evaluation, root / "results/validation", config, demo=False, metadata=metadata,
        calibrator=cal, persist_production_calibrator=False)
    record = {
        "version": 1, "frozen_at_utc": now(), "git": state,
        "authorization": {"source": "user_chat", "date": "2026-12-09",
                          "scope": "Complete member 3 integration, calibration and prespecified final experiments",
                          "team_wide_signoff_claimed": False},
        "model_id": model_id, "model_freeze_sha256": metadata["model_freeze_sha256"],
        "model_sha256": model_record["sha256"], "config": config,
        "sha256": {p: digest(root / p) for p in POLICY_FILES + [CALIBRATOR, "artifacts/member2_freeze.json"]},
        "data_sha256": {f"data/processed/{s}.csv": digest(root / f"data/processed/{s}.csv")
                        for s in ("conf_cal", "validation")},
        "n_conf_cal": len(cc), "n_validation": len(va), "q": cal.threshold(),
        "sensitivity_q": {str(a): cal.threshold(a) for a in config["sensitivity_alphas"]},
        "stage": "Policy and calibration frozen before this workflow opens Test",
        "validation_metrics_sha256": digest(root / "results/validation/decision_comparison.csv"),
    }
    save_json(root / FREEZE, record)
    print("Official policy frozen before Test access:", root / FREEZE)


def checked_freeze(root=ROOT):
    record = json.loads((root / FREEZE).read_text(encoding="utf-8"))
    if record["version"] != 1 or set(record["sha256"]) != set(POLICY_FILES + [CALIBRATOR, "artifacts/member2_freeze.json"]):
        raise ValueError("Invalid member 3 freeze record")
    for name, expected in record["sha256"].items():
        if digest(root / name) != expected:
            raise ValueError("Frozen policy hash mismatch: " + name)
    for name, expected in record["data_sha256"].items():
        if digest(root / name) != expected:
            raise ValueError("Calibration/Validation data hash mismatch: " + name)
    model_record = verified_record(root)
    if model_record["sha256"] != record["model_sha256"]:
        raise ValueError("Official model differs from policy freeze")
    cal = SplitConformal.load(root / CALIBRATOR)
    if cal.threshold() != record["q"] or len(cal.scores_) != record["n_conf_cal"]:
        raise ValueError("Calibrator differs from freeze")
    return record, cal


def event(root, payload):
    path = root / "results/member3/run_events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps({"at_utc": now(), **payload}, ensure_ascii=False) + "\n")


def final(root=ROOT):
    record, cal = checked_freeze(root)  # NO Test access before successful verification.
    if (root / "results/member3/completion.json").exists():
        raise RuntimeError("Final run already completed; preserve the existing results and provenance")
    freeze_hash = digest(root / FREEZE)
    event(root, {"stage": "final", "status": "started", "policy_freeze_sha256": freeze_hash})
    try:
        test = load_split("test", root)
        evaluation = prediction_frame(test, "test", record["model_id"])
        metadata = {"model_id": record["model_id"], "source": "team_final", "evaluation_split": "test",
                    "policy_freeze_sha256": freeze_hash, "model_freeze_sha256": record["model_freeze_sha256"],
                    "conf_cal_sha256": record["data_sha256"]["data/processed/conf_cal.csv"],
                    "evaluation_sha256": digest(root / "data/processed/test.csv"),
                    "conformal_config_sha256": digest(root / CALIBRATOR), "calibration_refitted_on_test": False}
        run(None, evaluation, root / "results", record["config"], demo=False, metadata=metadata,
            calibrator=cal, persist_production_calibrator=False)
        table = policy_table(test.ID, evaluation.probability, calibrator=cal, source="team_final", model=record["model_id"])
        table["prediction_set"] = table.prediction_set.map(json.dumps)
        table.to_csv(root / "results/team_predictions_test.csv", index=False, lineterminator="\n")
        audit = audit_fairness(test, table)
        audit.to_csv(root / "results/fairness_team_final.csv", index=False, lineterminator="\n")
        summarize_gaps(audit).to_csv(root / "results/fairness_team_final_gaps.csv", index=False, lineterminator="\n")
        if digest(root / CALIBRATOR) != record["sha256"][CALIBRATOR]:
            raise RuntimeError("Frozen conformal configuration changed during evaluation")
        files = [root / "results" / name for name in ("decision_comparison.csv", "sensitivity_analysis.csv",
                 "customer_decisions.csv", "team_predictions_test.csv", "fairness_team_final.csv", "fairness_team_final_gaps.csv", "run_manifest.json", "conformal_config.json")]
        files += sorted((root / "results/figures").glob("*.png"))
        completion = {"completed_at_utc": now(), **metadata, "n_test": len(test),
                      "output_sha256": {p.relative_to(root).as_posix(): digest(p) for p in files},
                      "selection_on_test": False, "prespecified_sensitivity_only": True}
        save_json(root / "results/member3/completion.json", completion)
        event(root, {"stage": "final", "status": "completed", "policy_freeze_sha256": freeze_hash})
    except Exception as exc:
        event(root, {"stage": "final", "status": "failed", "error": str(exc)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["freeze", "final", "verify"], required=True)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "final":
        final()
    else:
        checked_freeze()
        print("Frozen model, environment, policy and calibration hashes verified")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
