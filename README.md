# TrustCredit · 数据治理与可信决策

成员3的不确定性与金融决策模块见 [成员3使用说明](docs/member3/README.md)。
已对接成员1的固定数据、公平性接口及成员2的冻结模型。成员3正式实验采用先冻结校准与策略、再评价Test的流程，入口为scripts.member3_pipeline。

按课程任务书第4、5.1及6部分完成的数据治理、金融特征工程、EDA和群体公平性审计。
数据、代码、真实分析结果及报告均可离线读取；首次下载或安装依赖需要网络。普通CPU即可运行，无API密钥和GPU依赖。

## 快速使用

正式模型严格要求Python 3.11及完整锁定依赖。从仓库根目录运行（Windows PowerShell）：

```powershell
py -3.11 -m venv .venv311
./.venv311/Scripts/python.exe -m pip install -r requirements.lock.txt
./.venv311/Scripts/python.exe -m src.data --verify
./.venv311/Scripts/python.exe -m pytest -q
```

Linux/macOS使用python3.11创建环境，并把 `./.venv311/Scripts/python.exe` 换成 `./.venv311/bin/python`。
需完全锁定依赖时使用 `requirements.lock.txt`，它记录了实际运行环境的全部包版本。
现有仓库已附所有原始与处理后数据，直接 `--verify` 即可，不需再次划分或训练。

完整复现成员一交付：

```powershell
./.venv311/Scripts/python.exe -m src.data --prepare
./.venv311/Scripts/python.exe -m scripts.eda
./.venv311/Scripts/python.exe -m scripts.reference_audit
./.venv311/Scripts/python.exe -m scripts.fairness_figures
./.venv311/Scripts/python.exe -m scripts.build_report
./.venv311/Scripts/python.exe -m scripts.verify_delivery
```

`--prepare` 优先读取已有官方Excel；缺少源文件时从UCI下载。
已有五份数据文件会按清单核验，不会自动改动其划分。`--overwrite`仅用于全组明确协调后的重新建立数据版本。
参考实验复现是固定配置运行，不应根据测试结果修改参数。最终团队集成时应由成员2、3决定正式实验冻结与统一测试时点。

## 交付物与目录

```text
TrustCredit/
├── README.md / requirements.txt / requirements.lock.txt / NOTICE.md
├── config/reference_audit.json           # 测试前指定的参考实验配置
├── data/
│   ├── raw/                             # 官方ZIP、Excel、统一CSV
│   ├── processed/                       # 五份固定CSV及split_manifest.json
│   └── schema.json                      # 字段、类型、单位、有效值、计算规则
├── src/
│   ├── data.py                          # 下载、检查、划分、加载和核验
│   ├── features.py                      # 单条/批量统一特征工程
│   └── fairness.py                      # 分组公平性审计与CLI
├── scripts/                             # EDA、真实参考实验、图表、报告与验收
├── artifacts/reference/                 # 参考模型及冻结记录，与团队正式模型区分
├── results/
│   ├── figures/                         # 6张EDA图及2张公平性图
│   ├── eda/                             # 每张EDA图的真实源汇总
│   ├── fairness.csv / fairness_gaps.csv
│   ├── data_quality.json
│   ├── feature_ablation_validation.csv   # E1：19/25特征的验证集对照
│   ├── reference_predictions_test.csv    # E9：3000人×4策略逐客户真实预测
│   ├── reference_model_metrics.csv / reference_policy_summary.csv
│   └── reference_audit_summary.json / delivery_checks.json
├── report/
│   ├── member1_report.md                # 可直接并入报告的数据与公平性章节
│   ├── data_dictionary.md / fairness_methodology.md
│   ├── member1_slides.md                # 对应答辩页面的内容与图表索引
│   └── plan.md                          # 课程原任务书
├── tests/
├── pages/                               # 留给成员5
└── notebooks/                           # 可选探索目录
```

沿用第6部分的data/src/artifacts/results/report/tests等目录。其他成员的训练、决策、反事实、Streamlit模块和正式模型文件由各自负责；此处没有用空实现冒充完成。
成员一协作分支为 `feature/data`。

## 严格遵守第4部分的数据约定

UCI数据集350；30,000人；金额单位NT$；标签y=0/1；固定种子42；按y分层。

| 文件 | 数量 | 违约人数 | 用途 |
|---|---:|---:|---|
| train.csv | 18,000 | 3,981 | 训练与交叉验证 |
| prob_cal.csv | 3,000 | 663 | 概率校准 |
| conf_cal.csv | 3,000 | 664 | 共形校准 |
| validation.csv | 3,000 | 664 | 参数与策略调试 |
| test.csv | 3,000 | 664 | 冻结后的最终统一评估 |

五份数据各有25列原始字段，保留ID、人口属性与y；模型输入需通过特征函数提取。
按Test→Validation→Conf-Cal→Prob-Cal顺序逐次分层留出3,000人，剩余Train；每次random_state=42。
同一客户ID不跨子集；SHA-256清单锁定CSV内容。不得由其他成员自行重新划分。

## 给成员2、4的数据接口

```python
from src.data import load_split
from src.features import build_features, FeatureBuilder

train = load_split("train")
y_train = train["y"]
X_train = build_features(train)          # 有序19个原始金融字段+6个衍生字段
x_one = build_features(train.iloc[0])   # 单个客户，同样返回DataFrame

scenario = train.iloc[[0]].copy()
scenario["PAY_AMT1"] += 1000
X_scenario = build_features(scenario)   # 修改原始字段后重算全部衍生字段
```

默认排除ID、y、SEX、AGE、EDUCATION、MARRIAGE。不得把整份原始CSV直接送入模型。
`FeatureBuilder`是sklearn无状态转换器；标准化、填补等有拟合过程的步骤应放入仅在Train拟合的Pipeline。
负账单与负状态编码原样保留，不把负数当作缺失或异常删除。
比值不截断为1：使用率可高于100%。非正额度、缺字段、NaN和无穷大会报错。
零/负账单按固定正部规则计算，`payment_bill_proxy`分母下限为1 NT$，属于历史代理指标。

## 给成员2、3、5的公平性接口

每个策略提交完整逐客户预测表，必须包含：

| 列 | 含义 |
|---|---|
| ID | 与评估CSV完全对应的样本ID |
| strategy | S0/S1/S2/S3或明确版本名 |
| probability | 核心模型违约概率，0–1 |
| decision | LOW_RISK / REVIEW / HIGH_RISK |
| source（建议） | team_final等结果版本 |
| model（建议） | 模型名称和版本 |

每个策略恰好一行/ID，必须覆盖整份评估集，不能只提供自动决策样本。可使用长表。

```python
import pandas as pd
from src.data import load_split
from src.fairness import audit_fairness

test = load_split("test")
predictions = pd.read_csv("results/team_predictions_test.csv")
audit = audit_fairness(test, predictions)
audit.to_csv("results/fairness_team_final.csv", index=False)
```

也可运行：

```powershell
./.venv311/Scripts/python.exe -m src.fairness --data data/processed/test.csv --predictions results/team_predictions_test.csv --output results/fairness_team_final.csv
```

主要列：n、实际违约率、0.5阈值预测违约率、classifier_fpr/fnr、策略fpr/fnr、三类决策率、按真实类别的审核率、自动决策覆盖率及automatic_fpr/fnr。
FPR/FNR的主分母为本组全部对应真实类别，REVIEW独立报告；条件自动错误率另列。
分母为0输出NaN；小组/类别/自动决策支持不足均通过is_unstable和stability_note标注。
详见[审计方法](report/fairness_methodology.md)。

## 本次真实结果及使用边界

`results/fairness.csv` 已使用真实数据生成，覆盖S0–S3及性别、年龄、学历、婚姻群体。
当前来源是 `reference_audit`：为独立交付成员一而复现计划中固定HGB、逻辑回归、Sigmoid校准与决策规则；不声称为尚未接入的团队最终系统输出。
参考模型在Train拟合、Prob-Cal校准、Conf-Cal计算q；Validation只用于E1对照。
`artifacts/reference/frozen_run.json` 在Test加载前写入参数、代码及模型哈希。无基于测试集调参。

参考核心HGB测试ROC-AUC约0.784；共形覆盖率90.03%。S2人工审核率97.57%，S3为43.17%。
这些结果提醒我们：错误率下降要结合审核负担解释，不能认定三元机制必然更好或更公平。
完整实际数值和分析见[成员一报告](report/member1_report.md)。

数据没有缺失和重复ID；保留35条除ID外的重复后续记录。训练与测试存在51种相同金融画像，已披露潜在评估偏差。
历史数据、代理变量、小群体样本不足、共形的边际保证以及未观察的真实人工审核结果，都限制结论外推。
不使用敏感属性不等于没有偏差。

## 来源

[UCI原始数据与许可](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)；
[Sigmoid校准与冻结已训练估计器](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html)。
数据再分发与转换说明见[NOTICE](NOTICE.md)。
