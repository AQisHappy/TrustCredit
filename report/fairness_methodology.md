# 公平性审计方法与接口

本文件规定成员一公平性结果的统计口径。最终实测分析见公平性章节；`results/fairness.csv` 的数值必须由真实标签、真实模型概率与真实决策输出计算。单元测试中手工构造的小样本仅验证公式，不进入正式实验结果。

## 数据输入与可复现性

`src.fairness.audit_fairness(data, predictions)` 接受两个 DataFrame：

- `data`：每位客户一行，包含唯一 `ID`、二元真实标签 `y` 和人口属性。
- `predictions`：每个 `(ID, strategy)` 一行，包含 `ID`、`strategy`、`probability` 和 `decision`；可附带同一策略内固定的 `source`、`model` 元数据。
- `probability` 为区间 `[0,1]` 的违约概率；`decision` 仅允许 `LOW_RISK`、`REVIEW`、`HIGH_RISK`。

代码严格按 ID 连接；每种策略都必须覆盖输入数据中的全部且仅有这些 ID。重复 ID、缺少客户、多余客户、非法概率、非法标签均抛出错误，不按行号拼接，也不静默丢弃无法连接的记录。对正式测试集的分析应在模型、主要参数、特征规则冻结后运行；不得依据群体测试结果重新挑选模型或阈值。

命令行用法（在项目根目录运行）：

```bash
python -m src.fairness --data data/processed/test.csv --predictions results/reference_predictions_test.csv --output results/fairness.csv
```

这会生成 `fairness.csv` 和 `fairness_gaps.csv`。后续对接成员二、三的正式输出时，保持输入列契约，换用正式预测文件即可复算。参考审计模型生成的真实结果应标注 `source=reference_audit`，其结论仅适用于该冻结的参考配置，不等于尚未交付的团队最终模型结果。

## 群体定义

默认分别按以下属性进行单维审计，并输出每种策略的 `OVERALL` 总体行：

| 属性 | 分组规则 |
|---|---|
| `SEX` | `1=male`、`2=female`；其他编码单独保留 |
| `AGE_GROUP` | `<30`、`30–39`、`40–49`、`50–59`、`60+`，左闭右开，边界预先固定 |
| `EDUCATION` | `1=graduate school`、`2=university`、`3=high school`、`4=others`；其他编码分别标为 `undocumented` |
| `MARRIAGE` | `1=married`、`2=single`、`3=others`；其他编码分别标为 `undocumented` |

年龄缺失、非数值或非正数进入 `unknown`；其他人口属性缺失进入 `unknown (missing)`，不得删除。未获数据源明确解释的编码不擅自赋予含义，也不把这些编码合并为一个具有推断含义的群体。数据源字段解释见 [UCI 数据集页面](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)。

默认模型输入不包含这些人口属性；审计使用保留的原始属性。模型仍可能通过信用额度、账单和还款行为等相关变量产生群体差异，因此排除人口属性不能作为公平性的证明。

## 指标与分母

对某一策略、某一群体，设样本数为 `N`，实际违约人数为 `N1`，实际未违约人数为 `N0`。所有比率保留为 `[0,1]` 小数，展示时可转为百分比。

| 输出列 | 定义 |
|---|---|
| `n`、`n_default`、`n_nondefault` | `N`、`N1`、`N0` |
| `actual_default_rate` | `N1/N` |
| `mean_probability` | 预测违约概率的均值；与预测违约人数比例区分 |
| `predicted_default_rate` | `count(probability >= 0.5)/N`，固定模型分类阈值 |
| `classifier_fpr` | `count(y=0 且 probability>=0.5)/N0` |
| `classifier_fnr` | `count(y=1 且 probability<0.5)/N1` |
| `fpr` | `count(y=0 且 decision=HIGH_RISK)/N0`，策略的错误高风险判定率 |
| `fnr` | `count(y=1 且 decision=LOW_RISK)/N1`，策略的违约客户错误放行率 |
| `low_risk_rate` | `count(LOW_RISK)/N` |
| `review_rate` | `count(REVIEW)/N` |
| `high_risk_rate` | `count(HIGH_RISK)/N` |
| `default_review_rate` | `count(y=1 且 REVIEW)/N1` |
| `nondefault_review_rate` | `count(y=0 且 REVIEW)/N0` |
| `automatic_coverage` | `count(decision!=REVIEW)/N` |
| `automatic_fpr` | `count(y=0 且 HIGH_RISK)/count(y=0 且 decision!=REVIEW)` |
| `automatic_fnr` | `count(y=1 且 LOW_RISK)/count(y=1 且 decision!=REVIEW)` |
| `automatic_accuracy` | `count((y=0 且 LOW_RISK)或(y=1 且 HIGH_RISK))/count(decision!=REVIEW)` |

同时输出 `false_positive_n`、`false_negative_n`、三类决策人数，以及自动决策中的实际正负类人数，便于直接核对分母。`prediction_threshold` 固定为 0.5，与 S1–S3 使用的成本阈值或预测集合规则分开记录。

三元决策的 `REVIEW` 不被计入 `HIGH_RISK`，也不被计入 `LOW_RISK`。因此 `fpr/fnr` 的下降可能仅反映更多样本转交人工审核，不表示整体错误已减少；必须同时观察人工审核率、自动决策覆盖率和 `automatic_fpr/fnr`。本审计不假定人工审核完全正确，也不把人工审核后的未知结果记为正确分类。

对二元策略，人工审核率应为 0，自动覆盖率为 1；此时 `fpr=automatic_fpr`、`fnr=automatic_fnr`。若为固定 0.5 阈值的 S0，策略错误率还应与模型分类错误率一致。

分母为 0 的指标为 `NaN`，导出的 CSV 为留空单元格；它们不代表 0% 错误。计算群体差值时忽略未定义值，只有至少两个群体有定义值才报告差值。

## 小样本和描述性差异

默认 `min_group_size=100`、`min_class_size=30`，均为预先规定的报告提示阈值，可通过参数显式修改，不基于测试结果优化。满足任意条件时 `is_unstable=True`，并在 `stability_note` 中逐项记录：

- 群体总样本量少于 100。
- 实际违约或未违约人数少于 30。
- 自动决策子集中实际违约或未违约人数少于 30。

小样本仍完整报告，不据此删去不利群体。`fairness_gaps.csv` 对各属性、各策略报告指标的 `max−min` 差值（原始比例单位；乘 100 后为百分点），保留是否涉及不稳定群体的标记。这些值是描述性点估计，不是显著性检验，也不证明某种策略满足法定或其他形式化公平标准。当前未计算置信区间，且年龄等人口属性可能与收入、财务状态、历史风险等因素相关，因此无法从差异直接推断歧视或因果机制。

## 审计局限

数据是 2005 年台湾地区信用卡客户的历史截面，结果不能直接外推到当前借贷人群；随机划分也不是时间外或机构外验证。群体样本量、基础违约率不同会影响错误率和审核率。审计主要是单维比较，未覆盖所有交叉群体或个体公平性。三元策略通过人工审核分流会改变自动决策样本组成，因此应同时报告选择后的错误率及覆盖率。参考模型结果是可复现的实际计算结果，但仍应在团队最终冻结的模型和策略接入后重新运行同一审计接口。
