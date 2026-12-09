"""Validation permutation importance and raw-field customer sensitivities."""
import pandas as pd
from sklearn.inspection import permutation_importance

from src import model
from src.features import RAW_FINANCIAL_FEATURES, build_features


def global_importance(estimator, features, labels):
    scores = permutation_importance(estimator, features, labels, scoring="roc_auc",
                                    n_repeats=10, random_state=42, n_jobs=1)
    table = pd.DataFrame({"feature": features.columns, "mean_auc_drop": scores.importances_mean,
                          "std_auc_drop": scores.importances_std})
    return table.sort_values("mean_auc_drop", ascending=False, kind="stable", ignore_index=True)


def explain_customer(x_raw) -> pd.DataFrame:
    """Rank individual raw-field substitutions by absolute probability change."""
    features = build_features(x_raw)
    if len(features) != 1:
        raise ValueError("explain_customer expects exactly one customer")
    raw = features[RAW_FINANCIAL_FEATURES].iloc[0].to_dict()
    references = model.load_bundle("main", model.ROOT)["references"]
    variants = [dict(raw, **{k: references[k]}) for k in RAW_FINANCIAL_FEATURES]
    p = model.predict_risk([raw, *variants])
    rows = pd.DataFrame({"feature": RAW_FINANCIAL_FEATURES, "current_value": list(raw.values()),
                         "reference_value": [references[k] for k in raw],
                         "original_probability": p[0], "modified_probability": p[1:],
                         "risk_change": p[1:] - p[0]})
    return rows.sort_values("risk_change", key=abs, ascending=False, kind="stable").head(5).reset_index(drop=True)
