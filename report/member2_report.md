# Member 2 · Credit risk modeling

## Development results

The prespecified primary model, sigmoid-calibrated HistGradientBoosting (HGB), scored 0.7875 ROC-AUC and 0.5470 average precision on the 3,000-row Validation split. At the fixed 0.5 threshold it detected 32.83% of observed defaults with 67.08% precision. RF had the highest Validation ROC-AUC of the three base models. These results describe the canonical Validation cohort.

| Model, 25 features | ROC-AUC | PR-AUC (AP) | Precision | Recall | F1 | Brier | Log loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| HGB base | .787520 | .547031 | .647368 | .370482 | .471264 | .134412 | .427461 |
| HGB sigmoid | .787520 | .547031 | .670769 | .328313 | .440849 | .134564 | .427503 |
| LR base | .761401 | .506322 | .633028 | .311747 | .417760 | .140215 | .446913 |
| LR sigmoid | .761401 | .506322 | .640138 | .278614 | .388248 | .140385 | .446749 |
| RF base | .790056 | .552425 | .645503 | .367470 | .468330 | .133962 | .425199 |

For HGB the sigmoid mapping preserved ranking. Both probability losses rose slightly, and fewer defaults crossed the classification threshold. LR calibration also preserved ranking and yielded mixed loss changes. The protocol fixed the calibration method before evaluation. [Full-precision model metrics](../results/model_metrics.csv)

## Frozen-model Test evaluation

The five prespecified variants were evaluated on the 3,000-row canonical Test split using the artifacts identified in the Member 2 freeze record. Classification uses the fixed 0.5 threshold. This evaluation covers Member 2 model performance only.

| Model | ROC-AUC | Average precision | Precision | Recall | F1 | Brier | Log loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| HGB base | 0.783735 | 0.552221 | 0.681159 | 0.353916 | 0.465808 | 0.133677 | 0.426853 |
| HGB sigmoid | 0.783735 | 0.552221 | 0.718543 | 0.326807 | 0.449275 | 0.134199 | 0.427707 |
| LR base | 0.751652 | 0.503959 | 0.647458 | 0.287651 | 0.398332 | 0.142125 | 0.451216 |
| LR sigmoid | 0.751652 | 0.503951 | 0.671698 | 0.268072 | 0.383208 | 0.142180 | 0.450924 |
| RF base | 0.784998 | 0.568593 | 0.685294 | 0.350904 | 0.464143 | 0.133726 | 0.426023 |

HGB sigmoid calibration preserved ranking and raised precision while reducing recall. Both probability losses increased slightly. RF had the highest observed average precision. These descriptive comparisons do not establish a statistically significant difference.

![Test ROC curve](../results/figures/model_roc_curve.png)

![Test Precision–recall curve](../results/figures/model_pr_curve.png)

![Test HGB calibration curve](../results/figures/model_calibration_curve.png)

## Training and E1 feature ablation

All six base fits used the same 18,000 Train records. The sole feature-building implementation is `src.features.build_features`. The 19-column arm selects the raw financial fields from its output, while the 25-column arm adds its six derived columns. ID, target and demographics are excluded. LR fits StandardScaler and LogisticRegression together on Train with max_iter=1000. RF uses 100 trees, max_depth=10 and n_jobs=2. HGB uses 150 iterations, 15 leaves, learning_rate=0.1 and early_stopping=False, matching the reference settings. All model seeds are 42. There was no hyperparameter or threshold search.

| Base model | ROC-AUC 19 → 25 | Average precision 19 → 25 |
|---|---:|---:|
| LR | .7265 → .7614 | .4941 → .5063 |
| RF | .7873 → .7901 | .5558 → .5524 |
| HGB | .7765 → .7875 | .5334 → .5470 |

Engineered features gave LR the largest ranking gain. RF improved slightly on ROC-AUC while its average precision fell. These are paired comparisons on the same Validation rows. [Six ablation runs](../results/member2/feature_ablation_validation.csv)

Only the 25-column LR and HGB received sigmoid calibration. Each fitted estimator, including the LR scaler, was wrapped in FrozenEstimator. The sigmoid was fitted on 3,000 separate Prob-Cal records. Predictions target class 1. Precision, recall and F1 count probabilities at or above 0.5 as predicted defaults. Financial thresholds and conformal calibration are downstream tasks.

## Global and customer explanations

![Validation permutation importance with one-standard-deviation error bars](../results/figures/model_feature_importance.png)

Shuffling recent repayment status (PAY_0) produced the largest mean ROC-AUC decrease, 0.0420, followed by max_delay at 0.0352. The chart shows the ten highest of 25 mean decreases over ten permutations per feature with seed 42. Error bars describe variation across shuffles. Correlated predictors can share importance, and independently shuffling derived inputs can produce inconsistent combinations. [Complete importance table](../results/member2/permutation_importance_validation.csv)

For a local explanation, the model replaces each of the 19 raw financial fields in turn with its Train median, using the observed lower median for repayment codes. After each substitution it rebuilds the derived features and computes the change in calibrated default probability. The five largest absolute changes describe model sensitivity. Changing a historical bill in isolation may produce an inconsistent financial history, so these changes cannot establish a causal effect or a feasible action.

Historical Taiwan credit records and the repeated financial profiles documented by Member 1 limit generalization to new borrowers, lenders and periods.

## Team integration

Use Python 3.11 and the repository lockfile. The published freeze records all artifact digests, source hashes, split-manifest hash and package versions. The three models were serialized and reloaded before freeze publication. Keep the repository layout intact and use the public APIs from a checkout containing the freeze. [Freeze record](../artifacts/member2_freeze.json)

### Synthetic Example

The following records are constructed from constants solely to demonstrate the public interfaces.

```python
from src.features import RAW_FINANCIAL_FEATURES
from src.model import predict_risk
from src.explain import explain_customer

customer = dict.fromkeys(RAW_FINANCIAL_FEATURES, 0)
customer["LIMIT_BAL"] = 100000
customers = [customer, dict(customer, PAY_0=2)]
main_probabilities = predict_risk(customers)
lr_probabilities = predict_risk(customers, model_name="lr")
sensitivity = explain_customer(customer)
```

Both prediction calls return one probability per input row in its original order, including single-row calls. For Member 4 substitutions, update raw customer fields and call the API again. RF is frozen for the three-model comparison. Member 3 can consume the main probabilities for conformal calibration and decision policies. Member 5 can use the sensitivity table directly.
