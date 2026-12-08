"""Real-data supporting experiment for member 1; not a substitute for team model modules.

Configuration is prescribed in config/reference_audit.json before Test is read.
python -m scripts.reference_audit (one complete reproducible reference experiment)
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import math
import platform
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from threadpoolctl import threadpool_limits
from src.data import load_split
from src.features import build_features, RAW_FINANCIAL_FEATURES
from src.fairness import audit_fairness

ROOT=Path(__file__).resolve().parents[1]

def conformal_quantile(y,p,alpha=.1):
    y=np.asarray(y)
    scores=np.where(y==1,1-p,p)
    k=math.ceil((len(scores)+1)*(1-alpha))
    return float(np.sort(scores)[k-1]) if k<=len(scores) else float("inf")

def policies(p,q,c):
    p=np.asarray(p,dtype=float)
    if p.ndim!=1 or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError("Probabilities must be finite and in [0,1]")
    tau=c["cost_fp"]/(c["cost_fn"]+c["cost_fp"])
    include0=p<=q
    include1=(1-p)<=q
    low,review,high="LOW_RISK","REVIEW","HIGH_RISK"
    return {
        "S0":np.where(p>=.5,high,low),
        "S1":np.where(p>tau,high,low),
        "S2":np.array([low,high,review])[np.argmin(np.column_stack([c["cost_fn"]*p,c["cost_fp"]*(1-p),np.full(len(p),c["cost_review"])]),axis=1)],
        "S3":np.where(include0 & ~include1 & (p<=tau),low,np.where(include1 & ~include0 & (p>tau),high,review))
    }

def metrics(y,p):
    return {"roc_auc":roc_auc_score(y,p),"pr_auc":average_precision_score(y,p),
            "brier_score":brier_score_loss(y,p),"log_loss":log_loss(y,p)}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    cfg_path=ROOT/"config/reference_audit.json"
    c=json.loads(cfg_path.read_text(encoding="utf-8"))
    dest=ROOT/"artifacts/reference"
    dest.mkdir(parents=True,exist_ok=True)
    results=ROOT/"results"
    tr=load_split("train"); pc=load_split("prob_cal"); cc=load_split("conf_cal"); va=load_split("validation")
    xtr,xpc,xcc,xva=[build_features(d) for d in [tr,pc,cc,va]]
    models={}; rows=[]
    for family in ["LR","HGB"]:
        for mode in ["raw19","engineered25"]:
            cols=list(RAW_FINANCIAL_FEATURES) if mode=="raw19" else list(xtr.columns)
            base=(make_pipeline(StandardScaler(),LogisticRegression(**c["lr"],random_state=c["seed"])) if family=="LR"
                  else HistGradientBoostingClassifier(**c["hgb"],random_state=c["seed"]))
            base.fit(xtr[cols],tr.y)
            cal=CalibratedClassifierCV(FrozenEstimator(base),method="sigmoid")
            cal.fit(xpc[cols],pc.y)
            rows.append({"model":family,"features":mode,"split":"validation",**metrics(va.y,cal.predict_proba(xva[cols])[:,1])})
            if mode=="engineered25":
                models[family]=cal
                joblib.dump({"model":cal,"feature_names":cols,"source":"reference_audit"},dest/("main_model.joblib" if family=="HGB" else "lr_model.joblib"))
            print(f"Trained/calibrated {family} {mode}",flush=True)
    pd.DataFrame(rows).to_csv(results/"feature_ablation_validation.csv",index=False)
    pcc=models["HGB"].predict_proba(xcc)[:,1]
    q=conformal_quantile(cc.y,pcc,c["alpha"])
    # Persist audit evidence BEFORE touching Test. Config/features never selected on Test.
    frozen={"config":c,"config_sha256":sha(cfg_path),"frozen_at_utc":datetime.now(timezone.utc).isoformat(),
            "split_manifest_sha256":sha(ROOT/"data/processed/split_manifest.json"),
            "source_code_sha256":sha(Path(__file__)),"features_code_sha256":sha(ROOT/"src/features.py"),
            "n_conf_cal":len(cc),"conformal_q":q,"sklearn":sklearn.__version__,"python":platform.python_version(),
            "model_sha256":{p.name:sha(p) for p in dest.glob("*.joblib")},
            "stage":"Models, alpha, thresholds, age bins frozen before Test load"}
    (dest/"frozen_run.json").write_text(json.dumps(frozen,ensure_ascii=False,indent=2),encoding="utf-8")
    te=load_split("test"); xt=build_features(te)
    p=models["HGB"].predict_proba(xt)[:,1]
    all_pred=[]; comparison=[]
    for strategy,decision in policies(p,q,c).items():
        all_pred.append(pd.DataFrame({"ID":te.ID,"strategy":strategy,"probability":p,"decision":decision,
            "source":"reference_audit","model":"sigmoid_HGB_25","set_has_0":p<=q,"set_has_1":(1-p)<=q}))
        loss=c["cost_fn"]*((te.y==1)&(decision=="LOW_RISK")).sum()+c["cost_fp"]*((te.y==0)&(decision=="HIGH_RISK")).sum()+c["cost_review"]*(decision=="REVIEW").sum()
        comparison.append({"strategy":strategy,"source":"reference_audit","n":len(te),"total_simulated_cost":loss,
                           "average_cost":loss/len(te),"review_rate":(decision=="REVIEW").mean()})
    preds=pd.concat(all_pred,ignore_index=True)
    preds.to_csv(results/"reference_predictions_test.csv",index=False)
    audit=audit_fairness(te,preds,min_group_size=c["min_group_size"],min_class_size=c["min_class_size"])
    audit.to_csv(results/"fairness.csv",index=False)
    pd.DataFrame(comparison).to_csv(results/"reference_policy_summary.csv",index=False)
    testmetrics=[{"model":k,"split":"test","source":"reference_audit",**metrics(te.y,m.predict_proba(xt)[:,1])} for k,m in models.items()]
    pd.DataFrame(testmetrics).to_csv(results/"reference_model_metrics.csv",index=False)
    coverage=np.where(te.y==0,p<=q,(1-p)<=q).mean()
    summary={"source":"reference_audit","n_test":len(te),"conformal_q":q,"alpha":c["alpha"],
             "coverage":float(coverage),"mean_set_size":float(((p<=q).astype(int)+((1-p)<=q).astype(int)).mean()),
             "test_predictions_sha256":sha(results/"reference_predictions_test.csv"),
             "caveat":"Real reference results, not team final integrated predictions. Review outcomes are not observed."}
    (results/"reference_audit_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
