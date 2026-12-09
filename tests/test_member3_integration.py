"""Cross-member mathematical and fairness contracts; no Test data access."""
import numpy as np
import pandas as pd
import pytest

from scripts.reference_audit import conformal_quantile, policies
from src.decision import Costs, DecisionEngine, policy_table
from src.fairness import audit_fairness
from src.uncertainty import SplitConformal


def test_conformal_quantile_matches_member1_reference():
    p = np.array([.1, .4, .3, .8, .6, .1, .7, .9, .5])
    y = np.array([0, 1, 0, 1, 1, 0, 0, 1, 0])
    for alpha in (.05, .1, .2):
        assert SplitConformal(alpha).fit(p, y).threshold() == conformal_quantile(y, p, alpha)


def test_four_policies_match_member1_reference_including_ties():
    cal = SplitConformal().fit([.75] * 9, [0] * 9)
    for costs in (Costs(), Costs(1, 1, .25), Costs(1, 1, .5)):
        p = np.unique(np.r_[np.linspace(0, 1, 1001), costs.threshold, .25, .75])
        expected = policies(p, cal.threshold(), {"cost_fn": costs.c_fn, "cost_fp": costs.c_fp, "cost_review": costs.c_review})
        engine = DecisionEngine(cal, costs)
        for strategy in expected:
            assert engine.decide(p, strategy).decision.tolist() == expected[strategy].tolist()


def test_policy_table_integrates_with_fairness_by_id():
    data = pd.DataFrame({"ID": [30, 10, 20, 40], "y": [0, 1, 0, 1],
                         "SEX": [1, 1, 2, 2], "AGE": [22, 35, 48, 65],
                         "EDUCATION": [1, 2, 2, 3], "MARRIAGE": [1, 2, 1, 2]})
    cal = SplitConformal().fit([.75] * 9, [0] * 9)
    table = policy_table(data.ID, [.05, .95, .5, .3], calibrator=cal, source="unit_test")
    audit = audit_fairness(data, table.sample(frac=1, random_state=42))
    overall = audit[audit.group.eq("OVERALL")]
    assert set(overall.strategy) == {"S0", "S1", "S2", "S3"}
    assert overall.n.eq(4).all()
    np.testing.assert_allclose(overall.low_risk_rate + overall.review_rate + overall.high_risk_rate, 1)
    assert len(table) == 16


@pytest.mark.parametrize("ids", [[1, 1], [1], [1, None]])
def test_policy_table_rejects_invalid_ids(ids):
    cal = SplitConformal().fit([.75] * 9, [0] * 9)
    with pytest.raises(ValueError):
        policy_table(ids, [.1, .9], calibrator=cal)
