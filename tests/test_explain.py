import numpy as np

from src import model
from src.explain import explain_customer
from src.features import RAW_FINANCIAL_FEATURES
from tests.test_train import run


def test_local_replacements(run, monkeypatch):
    root, splits = run
    monkeypatch.setattr(model, "ROOT", root)
    row = splits["validation"].iloc[0].copy()
    original = model.predict_risk(row)[0]
    expected = {}
    for name, value in model.load_bundle("main", root)["references"].items():
        varied = row.to_dict()
        varied[name] = value
        expected[name] = model.predict_risk(varied)[0] - original
    order = sorted(RAW_FINANCIAL_FEATURES, key=lambda k: -abs(expected[k]))[:5]
    result = explain_customer(row)
    assert result.feature.tolist() == order
    np.testing.assert_allclose(result.risk_change, [expected[k] for k in order])
