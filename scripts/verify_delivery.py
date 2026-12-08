"""End-to-end acceptance checks for the complete member 1 handoff (no fitting)."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import re
import subprocess
import sys
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from src.data import verify_splits,load_split
from src.features import build_features,RAW_FINANCIAL_FEATURES,MODEL_FEATURES
from src.fairness import audit_fairness,summarize_gaps

ROOT=Path(__file__).resolve().parents[1]

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    checks={}
    manifest=verify_splits()
    splits={k:load_split(k) for k in manifest["splits"]}
    expected={"train":18000,"prob_cal":3000,"conf_cal":3000,"validation":3000,"test":3000}
    assert {k:len(v) for k,v in splits.items()}==expected,"Incorrect split sizes"
    ids=pd.concat([v.ID for v in splits.values()])
    assert len(ids)==30000 and ids.nunique()==30000,"ID overlap or lost samples"
    raw=pd.read_csv(ROOT/"data/raw/default_credit.csv")
    merged=pd.concat(splits.values(),ignore_index=True).sort_values("ID").reset_index(drop=True)
    pd.testing.assert_frame_equal(raw.sort_values("ID").reset_index(drop=True),merged)
    checks["canonical_data"]={"rows":30000,"id_unique":True,"raw_reconciles":True,"split_rows":expected}

    tr=splits["train"]
    features=build_features(tr)
    assert list(features)==list(MODEL_FEATURES) and features.shape==(18000,25)
    assert not set(["ID","y","SEX","AGE","EDUCATION","MARRIAGE"])&set(features)
    pd.testing.assert_frame_equal(build_features(tr.iloc[0]),features.iloc[[0]])
    checks["features"]={"raw_financial":len(RAW_FINANCIAL_FEATURES),"model_features":25,"single_batch_equal":True,"excluded_fields_absent":True}

    preds=pd.read_csv(ROOT/"results/reference_predictions_test.csv")
    saved=pd.read_csv(ROOT/"results/fairness.csv")
    recalculated=audit_fairness(splits["test"],preds)
    pd.testing.assert_frame_equal(saved,recalculated,check_dtype=False,atol=1e-12,rtol=1e-12)
    pd.testing.assert_frame_equal(pd.read_csv(ROOT/"results/fairness_gaps.csv"),summarize_gaps(recalculated),check_dtype=False,atol=1e-12,rtol=1e-12)
    assert np.allclose(saved[["low_risk_rate","review_rate","high_risk_rate"]].sum(axis=1),1)
    assert set(saved.strategy)=={"S0","S1","S2","S3"}
    assert {"SEX","AGE_GROUP","EDUCATION","MARRIAGE","OVERALL"}<=set(saved.group)
    assert "stability_note" in saved and saved.is_unstable.any()
    model=joblib.load(ROOT/"artifacts/reference/main_model.joblib")
    p=model["model"].predict_proba(build_features(splits["test"]))[:,1]
    expected_p=preds[preds.strategy=="S0"].set_index("ID").loc[splits["test"].ID,"probability"].to_numpy()
    assert np.allclose(p,expected_p,atol=1e-12),"Saved model does not reproduce recorded probabilities"
    frozen=json.loads((ROOT/"artifacts/reference/frozen_run.json").read_text(encoding="utf-8"))
    assert frozen["config_sha256"]==sha(ROOT/"config/reference_audit.json")
    assert frozen["source_code_sha256"]==sha(ROOT/"scripts/reference_audit.py")
    assert frozen["features_code_sha256"]==sha(ROOT/"src/features.py")
    assert frozen["split_manifest_sha256"]==sha(ROOT/"data/processed/split_manifest.json")
    for name,digest in frozen["model_sha256"].items():
        assert digest==sha(ROOT/"artifacts/reference"/name)
    checks["fairness"]={"audit_rows":len(saved),"prediction_rows":len(preds),"recomputes_from_real_predictions":True,"saved_model_reproduces_probabilities":True,"review_separate":True,"frozen_configuration_matches":True}

    figures=sorted((ROOT/"results/figures").glob("*.png"))
    assert len(figures)>=8
    for path in figures:
        with Image.open(path) as im:
            assert im.width>=1000 and im.height>=600
            im.verify()
    required=["src/data.py","src/features.py","src/fairness.py","data/schema.json",
              "report/member1_report.md","report/data_dictionary.md","report/fairness_methodology.md",
              "report/member1_slides.md","README.md","NOTICE.md"]
    assert all((ROOT/p).is_file() for p in required)
    checks["deliverables"]={"required_files_present":True,"figure_count":len(figures),"figure_files_valid":True}
    tested=subprocess.run([sys.executable,"-m","pytest","-q"],cwd=ROOT,capture_output=True,text=True)
    (ROOT/"results/test_report.txt").write_text(tested.stdout+tested.stderr,encoding="utf-8")
    assert tested.returncode==0,"Tests failed; inspect results/test_report.txt"
    summary=[line for line in tested.stdout.splitlines() if " passed" in line][-1]
    checks["tests"]={"passed":True,"summary":summary}
    out={"verified_at_utc":datetime.now(timezone.utc).isoformat(),"scope":"Member 1, plan sections 4/5.1/6","all_passed":True,"checks":checks}
    (ROOT/"results/delivery_checks.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(out,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
