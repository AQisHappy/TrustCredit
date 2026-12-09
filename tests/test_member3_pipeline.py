"""Preserve holdout order and frozen calibration with isolated synthetic data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import member3_pipeline as pipeline
from scripts.run_experiments import digest, run, CONFIG_PATH
from src.uncertainty import SplitConformal


def test_prefitted_experiment_does_not_refit_or_modify_production_config(tmp_path, monkeypatch):
    cal = SplitConformal().fit([.2] * 9, [0] * 9)
    artifact = tmp_path / "frozen.json"
    cal.save(artifact)
    before = artifact.read_bytes()
    monkeypatch.setattr(SplitConformal, "fit", lambda *a, **k: pytest.fail("Refit after freeze"))
    evaluation = pd.DataFrame({"sample_id": [1, 2, 3], "y_true": [0, 1, 1], "probability": [.1, .9, .5]})
    config = json.loads(CONFIG_PATH.read_text())
    comparison, sensitivity = run(None, evaluation, tmp_path / "output", config, demo=False,
        metadata={"model_id": "toy", "evaluation_split": "test", "source": "unit_test"},
        calibrator=cal, persist_production_calibrator=False)
    assert len(comparison) == 4 and len(sensitivity) == 60
    assert artifact.read_bytes() == before


def test_dirty_checkout_cannot_freeze(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "verified_record", lambda root: {})
    monkeypatch.setattr(pipeline, "git_state", lambda root: {"clean": False})
    monkeypatch.setattr(pipeline, "load_split", lambda *a: pytest.fail("Holdout opened before clean commit"))
    with pytest.raises(RuntimeError, match="Commit"):
        pipeline.freeze(tmp_path)


def test_changed_policy_blocks_test_access(tmp_path, monkeypatch):
    cal = SplitConformal().fit([.2] * 9, [0] * 9)
    paths = pipeline.POLICY_FILES + [pipeline.CALIBRATOR, "artifacts/member2_freeze.json"]
    for name in paths:
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("placeholder")
    cal.save(tmp_path / pipeline.CALIBRATOR)
    record = {"version": 1, "sha256": {p: digest(tmp_path / p) for p in paths}, "data_sha256": {}}
    pipeline.save_json(tmp_path / pipeline.FREEZE, record)
    (tmp_path / "src/decision.py").write_text("modified after freeze")
    monkeypatch.setattr(pipeline, "load_split", lambda *a: pytest.fail("Test opened after policy tampering"))
    with pytest.raises(ValueError, match="hash mismatch"):
        pipeline.final(tmp_path)


def test_final_reads_only_test_and_preserves_calibration(tmp_path, monkeypatch):
    cal = SplitConformal().fit([.2] * 9, [0] * 9)
    cal.save(tmp_path / pipeline.CALIBRATOR)
    pipeline.save_json(tmp_path / pipeline.FREEZE, {"test_fixture": True})
    record = {"model_id": "synthetic_fixture", "model_freeze_sha256": "fixture",
              "config": json.loads(CONFIG_PATH.read_text()),
              "data_sha256": {"data/processed/conf_cal.csv": "fixture"},
              "sha256": {pipeline.CALIBRATOR: digest(tmp_path / pipeline.CALIBRATOR)}}
    data = pd.DataFrame({"ID": [1, 2, 3], "y": [0, 1, 1], "SEX": [1, 2, 1],
                         "AGE": [25, 35, 50], "EDUCATION": [1, 2, 3], "MARRIAGE": [1, 2, 1]})
    p = tmp_path / "data/processed/test.csv"
    p.parent.mkdir(parents=True)
    data.to_csv(p, index=False)
    calls = []
    def loader(name, root):
        calls.append(name)
        assert name == "test"
        return data
    monkeypatch.setattr(pipeline, "checked_freeze", lambda root: (record, cal))
    monkeypatch.setattr(pipeline, "load_split", loader)
    monkeypatch.setattr(pipeline, "predict_risk", lambda data, model_name: np.array([.1, .9, .5]))
    monkeypatch.setattr(SplitConformal, "fit", lambda *a, **k: pytest.fail("Refit during Test"))
    pipeline.final(tmp_path)
    assert calls == ["test"]
    assert digest(tmp_path / pipeline.CALIBRATOR) == record["sha256"][pipeline.CALIBRATOR]
    assert len(pd.read_csv(tmp_path / "results/team_predictions_test.csv")) == 12
    assert json.loads((tmp_path / "results/member3/completion.json").read_text())["calibration_refitted_on_test"] is False
    with pytest.raises(RuntimeError, match="already completed"):
        pipeline.final(tmp_path)
    assert calls == ["test"]
