"""Member 2 stage tests use synthetic records and isolated artifact paths."""
import shutil

import numpy as np
import pandas as pd
import pytest

from src import model, train
from src.features import RAW_FINANCIAL_FEATURES


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("member2")
    shutil.copytree(model.ROOT / "src", root / "src")
    for name in ("requirements.lock.txt", "data/processed/split_manifest.json"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(model.ROOT / name, root / name)
    splits = {}
    for i, name in enumerate(("train", "prob_cal", "validation", "test")):
        rng = np.random.default_rng(i)
        frame = pd.DataFrame(rng.integers(1, 10, (100, 19)), columns=RAW_FINANCIAL_FEATURES)
        frame["y"] = (frame.PAY_0 > 5).astype(int)
        frame.index += i * 100
        splits[name] = frame
    with pytest.MonkeyPatch.context() as patch:
        calls = []
        fitted = []
        for cls in (train.StandardScaler, train.LogisticRegression, train.RandomForestClassifier,
                    train.HistGradientBoostingClassifier, train.CalibratedClassifierCV):
            original_fit = cls.fit
            def checked_fit(self, x, y=None, *args, _fit=original_fit, _cls=cls, **kwargs):
                split = "prob_cal" if _cls is train.CalibratedClassifierCV else "train"
                assert y.index.equals(splits[split].index)
                fitted.append(_cls.__name__)
                return _fit(self, x, y, *args, **kwargs)
            patch.setattr(cls, "fit", checked_fit)
        def load(name, root):
            assert name in ("train", "prob_cal", "validation")
            calls.append(name)
            return splits[name]
        patch.setattr(train, "load_split", load)
        train.development(root)
        for name in ("StandardScaler", "LogisticRegression", "RandomForestClassifier",
                     "HistGradientBoostingClassifier", "CalibratedClassifierCV"):
            assert fitted.count(name) == 2
        assert calls == ["train", "prob_cal", "validation"]
    return root, splits


def test_development_and_final(run, monkeypatch):
    root, splits = run
    ab = pd.read_csv(root / "results/member2/feature_ablation_validation.csv")
    assert len(ab) == 6 and set(ab.split) == {"validation"}
    calls = []
    def load(name, root):
        calls.append(name)
        assert name == "test"
        return splits[name]
    monkeypatch.setattr(train, "load_split", load)
    monkeypatch.setattr(train, "make_base", lambda *args: pytest.fail("final attempted fit"))
    train.final_test(root)
    train.final_test(root)
    assert calls == ["test", "test"]
    assert len(pd.read_csv(root / "results/model_metrics.csv")) == 10
    assert len(pd.read_csv(root / "results/member2/permutation_importance_validation.csv")) == 25


def test_integrity_before_load(run, monkeypatch):
    root, _ = run
    monkeypatch.setattr(train, "load_split", lambda *a, **kw: pytest.fail("opened test"))
    for path in model.protected_paths():
        file = root / path
        data = file.read_bytes()
        try:
            file.write_bytes(data + b"x")
            with pytest.raises(ValueError, match="hash"):
                train.final_test(root)
        finally:
            file.write_bytes(data)


def test_threshold():
    scores = train.metrics([0, 1], np.array([0.49, 0.5]))
    assert scores["f1"] == scores["precision"] == scores["recall"] == 1
