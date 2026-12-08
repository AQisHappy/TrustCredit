"""Validate member 3 against member 1's reference model on Validation ONLY.

Does not train a model, read Test for scoring, or generate production artifacts.
"""
from pathlib import Path
import json
import math

import joblib
from threadpoolctl import threadpool_limits

from src.data import load_split, sha256_file
from src.features import build_features
from src.fairness import audit_fairness
from src.uncertainty import SplitConformal
from src.decision import policy_table
from scripts.run_experiments import CONFIG_PATH, run

ROOT = Path(__file__).resolve().parents[1]


def main():
    artifact = ROOT / "artifacts/reference/main_model.joblib"
    frozen = json.loads((artifact.parent / "frozen_run.json").read_text(encoding="utf-8"))
    model_hash = sha256_file(artifact)
    if model_hash != frozen["model_sha256"][artifact.name]:
        raise ValueError("Reference model hash differs from its freeze record")
    if sha256_file(ROOT / "src/features.py") != frozen["features_code_sha256"]:
        raise ValueError("Feature code differs from the reference model freeze record")
    saved = joblib.load(artifact)
    cc, va = load_split("conf_cal"), load_split("validation")
    model_id = "member1_reference_" + model_hash
    frames = []
    for data, split in ((cc, "conf_cal"), (va, "validation")):
        x = build_features(data)
        p = saved["model"].predict_proba(x[saved["feature_names"]])[:, 1]
        frame = data[["ID", "y"]].rename(columns={"ID": "sample_id", "y": "y_true"}).copy()
        frame["probability"] = p
        frame["model_id"] = model_id
        frame["split"] = split
        frames.append(frame)
    conf, evaluation = frames
    if set(conf.sample_id) & set(evaluation.sample_id):
        raise ValueError("Reference validation splits overlap")
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    output = ROOT / "results/member3_reference_validation"
    metadata = {"model_id": model_id, "source": "member1_reference_validation",
                "evaluation_split": "validation", "reference_model_sha256": model_hash,
                "conf_cal_sha256": sha256_file(ROOT / "data/processed/conf_cal.csv"),
                "evaluation_sha256": sha256_file(ROOT / "data/processed/validation.csv"),
                "not_team_final": True}
    run(conf, evaluation, output, config, demo=False, metadata=metadata)
    cal = SplitConformal.load(output / "conformal_config.json")
    if not math.isclose(cal.threshold(), frozen["conformal_q"], rel_tol=0, abs_tol=1e-12):
        raise ValueError("Conf-Cal threshold differs from the reference freeze record")
    preds = policy_table(va.ID, evaluation.probability, calibrator=cal,
                         source="member1_reference_validation", model=model_id)
    audit_fairness(va, preds).to_csv(output / "fairness_validation.csv", index=False, lineterminator="\n")
    print("Fairness integration passed; outputs use member 1 reference model and Validation only.")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
