import numpy as np
import pytest

from src import model
from tests.test_train import run


@pytest.mark.parametrize("alias", ["main", "lr"])
def test_raw_api(run, monkeypatch, alias):
    root, splits = run
    monkeypatch.setattr(model, "ROOT", root)
    rows = splits["validation"].iloc[:3]
    p = model.predict_risk(rows, alias)
    assert p.shape == (3,) and ((0 <= p) & (p <= 1)).all()
    for i, row in enumerate(rows.to_dict("records")):
        row.update(SEX=99, recent_utilization=-999)
        np.testing.assert_allclose(model.predict_risk(row, alias), p[i:i+1])
    with pytest.raises(ValueError):
        model.predict_risk(rows, "rf")
    with pytest.raises(ValueError):
        model.predict_risk(rows.drop(columns="PAY_0"))
    with pytest.raises(ValueError):
        model.predict_risk(rows.iloc[:0])
