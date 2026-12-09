# TrustCredit integration handoff

Use the `feature/model` branch of [hoooly-z/TrustCredit](https://github.com/hoooly-z/TrustCredit). The [Member 2 report](member2_report.md) includes Validation and Test metrics for the frozen models. The remaining milestone covers integrated team policies and applications.

## Environment and verification

Run from the repository root with Python 3.11 (frozen on 3.11.15). For a new checkout create a virtual environment with `python3.11 -m venv .venv`, activate it and run `python -m pip install -r requirements.lock.txt` followed by `python -m pip check`. From a trusted checkout verify the commit, environment, manifest and models before integration.

```sh
python - <<'PY'
import hashlib
from pathlib import Path
assert hashlib.sha256(Path("artifacts/member2_freeze.json").read_bytes()).hexdigest() == "2e1b16797557524d47aa39fb4ea0500e27ac468f7ab0708b600984043237b8c7"
from src.model import ROOT, verified_record, load_bundle
record = verified_record(ROOT)
assert len(record["sha256"]) == 9
for alias in ("main", "lr", "rf"):
    bundle = load_bundle(alias, ROOT)
    print(alias, bundle["family"], len(bundle["features"]))
PY
```

The verifier checks four source files, the split manifest, lockfile and three model files. A mismatch blocks loading. Consume these artifacts directly. Running training is unnecessary.

| Bundle | Use |
|---|---|
| `artifacts/main_model.joblib` | Calibrated HGB for risk, policy inputs and explanations |
| `artifacts/lr_model.joblib` | Calibrated LR for Member 4 cross-model validation |
| `artifacts/rf_model.joblib` | Frozen RF comparator for unified evaluation |

## Public API and executable synthetic smoke test

Supply named raw financial fields in source NT$ amounts and repayment codes. The 19 fields are LIMIT_BAL, PAY_0, PAY_2 through PAY_6, BILL_AMT1 through BILL_AMT6 and PAY_AMT1 through PAY_AMT6. A row mapping or Series represents a single customer. A DataFrame or list of row mappings represents a batch. The interface rebuilds derived features and returns a one-dimensional array of class-1 probabilities in input order. Keep IDs alongside the batch for downstream joins.

```python
import numpy as np
from src.features import RAW_FINANCIAL_FEATURES
from src.model import predict_risk
from src.explain import explain_customer

row = dict.fromkeys(RAW_FINANCIAL_FEATURES, 0)
row["LIMIT_BAL"] = 100000
batch = [row, dict(row, PAY_0=2)]
for alias in ("main", "lr"):
    single = predict_risk(row, model_name=alias)
    scores = predict_risk(batch, model_name=alias)
    assert single.shape == (1,) and scores.shape == (2,)
    np.testing.assert_allclose(single[0], scores[0])
    assert ((0 <= scores) & (scores <= 1)).all()
effects = explain_customer(row)
assert len(effects) == 5
np.testing.assert_allclose(effects.risk_change,
                           effects.modified_probability - effects.original_probability)
```

The audited synthetic batch gave main probabilities [0.2888578, 0.58116021] and LR probabilities [0.11868937, 0.35296881]. Missing or invalid raw fields, empty batches and unknown aliases raise errors. The explanation takes exactly one row and returns feature, current_value, reference_value, original_probability, modified_probability and risk_change. Rows rank the five largest absolute changes under separate Train-reference substitutions. Interpret signs as probability changes and present them as sensitivity estimates.

## Unified milestone readiness checklist

Use synthetic inputs or authorized development data for integration. Record each reviewer's name, reviewed commit and result. Items below await team sign-off.

- [ ] Member 1 checks raw schema, feature order, manifest identity, ID alignment and split ownership. Before authorization use the manifest file alone for held-out split metadata.
- [ ] Member 2 verifies the nine hashes and records environment checks and fresh-process smoke outputs in the integrated checkout.
- [ ] Member 3 exercises policies with synthetic probabilities and fixes costs, alpha, threshold rules, tie handling and expected outputs. Reserve real Conf-Cal for the authorized conformal calibration step.
- [ ] Member 4 tests feasible raw-field changes, consistent feature recomputation and both aliases on the same rows. Record constraints, budgets and random seeds.
- [ ] Member 5 exercises single and batch inputs, invalid-input feedback, class-1 probability display and signed sensitivity values in the application.
- [ ] All members record the integrated Git commit, clean status, lockfile, freeze record, configuration digests and reviewed test results. Agree on output paths and owners.
- [ ] Recheck manifest and artifact hashes from the integrated checkout. Record the frozen development metrics hash from the freeze record. Confirm reference and team outputs use distinct paths.
- [ ] Obtain explicit unified milestone authorization covering real held-out access. Use synthetic records for integrated checks pending team authorization. Member 2 completed its separate frozen-model Test evaluation.
- [ ] Once authorized, Member 3 verifies Conf-Cal through the canonical loader, computes the prespecified conformal quantity and freezes the policy before Test access. Record input hash, sample count and policy digest.
- [ ] At authorized Test evaluation, use the frozen integrated configuration, verify the Test CSV via the canonical loader, record final results and retain provenance for team predictions, metrics, figures and reports. Log failures and any reruns for review.
