# 数据字典与统一数据合同

本文与 `data/schema.json` 同步，供成员2、3、4、5直接接入。字段名区分大小写；金额统一为原始数据的 **NT$（新台币）**，不做汇率转换。

## 来源与样本

- 数据集：UCI Default of Credit Card Clients，30,000名信用卡客户。
- 数据背景：2005年中国台湾地区；历史数据仅供课程研究与模拟风险管理，不代表当前金融市场。
- 原始文件：`data/raw/default of credit card clients.xls`（首行为X1..X23，实际字段名在第二行，读取时使用 `header=1`）。
- 规范CSV：`data/raw/default_credit.csv`，UTF-8，25列；仅将目标名 `default payment next month` 统一为 `y`。
- [数据来源](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)；[DOI](https://doi.org/10.24432/C55S3H)；[CC BY 4.0许可](https://creativecommons.org/licenses/by/4.0/)。
- 引用：Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H
- 修改说明：统一目标字段名、CSV格式和数据顺序；新增固定分层划分及衍生特征。原始记录和原始金融取值保留。

## 原始字段（25列）

角色：`financial_predictor` 为19个原始模型金融特征，`audit_only` 仅用于公平性分析，`tracking_only` 仅用于追踪，`target` 为监督标签。

| 字段 | 类型 | 单位 | 角色 | 含义与有效取值 |
|---|---|---|---|---|
| `ID` | int64 | none | tracking_only | 原始客户编号，仅作追踪与关联，不进入模型。 唯一正整数 |
| `LIMIT_BAL` | int64 | NT$ | financial_predictor | 信用额度；保持原始金额单位。 正整数 |
| `SEX` | int64 | code | audit_only | 原始数据记录的性别编码。 1=男性；2=女性 |
| `EDUCATION` | int64 | code | audit_only | 教育程度。 1=研究生；2=大学；3=高中；4=其他 |
| `MARRIAGE` | int64 | code | audit_only | 婚姻状况。 1=已婚；2=单身；3=其他 |
| `AGE` | int64 | year | audit_only | 年龄；年龄分组只用于公平性审计。 正整数 |
| `PAY_0` | int64 | code | financial_predictor | 2005年9月的还款状态；PAY_0是最近一期，原始数据没有PAY_1。 整数[-2,9]；-1按时还款；1..8为逾期月数；9为9个月及以上 |
| `PAY_2` | int64 | code | financial_predictor | 2005年8月的还款状态；PAY_0是最近一期，原始数据没有PAY_1。 整数[-2,9]；-1按时还款；1..8为逾期月数；9为9个月及以上 |
| `PAY_3` | int64 | code | financial_predictor | 2005年7月的还款状态；PAY_0是最近一期，原始数据没有PAY_1。 整数[-2,9]；-1按时还款；1..8为逾期月数；9为9个月及以上 |
| `PAY_4` | int64 | code | financial_predictor | 2005年6月的还款状态；PAY_0是最近一期，原始数据没有PAY_1。 整数[-2,9]；-1按时还款；1..8为逾期月数；9为9个月及以上 |
| `PAY_5` | int64 | code | financial_predictor | 2005年5月的还款状态；PAY_0是最近一期，原始数据没有PAY_1。 整数[-2,9]；-1按时还款；1..8为逾期月数；9为9个月及以上 |
| `PAY_6` | int64 | code | financial_predictor | 2005年4月的还款状态；PAY_0是最近一期，原始数据没有PAY_1。 整数[-2,9]；-1按时还款；1..8为逾期月数；9为9个月及以上 |
| `BILL_AMT1` | int64 | NT$ | financial_predictor | 2005年9月账单金额。 整数，允许负数和0；负数不是自动删除依据 |
| `BILL_AMT2` | int64 | NT$ | financial_predictor | 2005年8月账单金额。 整数，允许负数和0；负数不是自动删除依据 |
| `BILL_AMT3` | int64 | NT$ | financial_predictor | 2005年7月账单金额。 整数，允许负数和0；负数不是自动删除依据 |
| `BILL_AMT4` | int64 | NT$ | financial_predictor | 2005年6月账单金额。 整数，允许负数和0；负数不是自动删除依据 |
| `BILL_AMT5` | int64 | NT$ | financial_predictor | 2005年5月账单金额。 整数，允许负数和0；负数不是自动删除依据 |
| `BILL_AMT6` | int64 | NT$ | financial_predictor | 2005年4月账单金额。 整数，允许负数和0；负数不是自动删除依据 |
| `PAY_AMT1` | int64 | NT$ | financial_predictor | 2005年9月还款金额。 非负整数 |
| `PAY_AMT2` | int64 | NT$ | financial_predictor | 2005年8月还款金额。 非负整数 |
| `PAY_AMT3` | int64 | NT$ | financial_predictor | 2005年7月还款金额。 非负整数 |
| `PAY_AMT4` | int64 | NT$ | financial_predictor | 2005年6月还款金额。 非负整数 |
| `PAY_AMT5` | int64 | NT$ | financial_predictor | 2005年5月还款金额。 非负整数 |
| `PAY_AMT6` | int64 | NT$ | financial_predictor | 2005年4月还款金额。 非负整数 |
| `y` | int64 | binary | target | 次月是否违约；仅用于训练/评价，不进入模型输入。 0=次月未违约；1=次月违约 |

特别注意：

1. `PAY_0` 对应2005年9月；`PAY_2` 对应8月；一直到 `PAY_6` 对应4月。不能为方便而把 `PAY_0` 自行改为 `PAY_1`。
2. UCI文字说明明确 `-1` 为按时还款，`1..9` 为逾期状态，但没有明确解释原始数据中的 `-2`、`0`。本项目原样保留，并标记为说明不足；不擅自将其解释为缺失或确切金融行为。
3. EDUCATION的0、5、6，MARRIAGE的0，不在UCI字段文字说明的标准类别中。原始数值保留；用于展示时可合并为Unknown/未说明，并保留原始编码计数。
4. 负数账单可能包含实际金融含义，不能直接删掉。原始字段中的负数完整保留。
5. 发现重复ID会报错；不同ID的相同金融画像或相同非ID整行记录保留，因为没有证据证明其为同一客户。跨集合可能存在相同画像，评价独立性仅保证ID层面，泛化结果可能偏乐观。
6. 数据质量汇总见 `results/data_quality.json`；异常数量和观测范围来自真实原始数据，不预填假定结果。

## 衍生金融特征（6列）

`build_features` 输出列为19个原始金融字段，加以下6列，共25列；输出不包含ID、y或人口属性。

| 字段 | 类型 | 单位 | 公式 | 含义 |
|---|---|---|---|---|
| `recent_utilization` | float64 | ratio | `max(BILL_AMT1,0)/LIMIT_BAL` | 最近一期非负账单与信用额度之比。 |
| `avg_utilization` | float64 | ratio | `mean(max(BILL_AMTi,0), i=1..6)/LIMIT_BAL` | 六个月平均非负账单与信用额度之比。 |
| `max_delay` | int64 | month_or_status_code | `max(0,PAY_0,PAY_2,PAY_3,PAY_4,PAY_5,PAY_6)` | 六个月最大逾期状态，最低为0。 |
| `delay_count` | int64 | month_count | `sum(PAY_j>0), j in [0,2,3,4,5,6]` | 六个月内还款状态大于0的月份数。 |
| `avg_payment` | float64 | NT$ | `mean(PAY_AMTi, i=1..6)` | 六个月平均还款金额。 |
| `payment_bill_proxy` | float64 | ratio | `mean(PAY_AMTi)/max(mean(max(BILL_AMTi,0)),1 NT$)` | 历史平均还款相对平均非负账单规模的代理指标；不是实际账单还款比例。 |

计算约定：

- 对每个月的账单分别截断到非负后，再计算平均账单水平；不是先求平均再截断。
- `LIMIT_BAL<=0`、金融字段缺失、非数值或非有限数值均抛出 `ValueError`。官方数据信用额度为正，无需学习填补规则。
- `payment_bill_proxy` 的分母下限固定为1 NT$。该规则用于避免除零，是预先指定常量，不是由测试集或全体样本拟合的统计量。
- 使用率不截断到1，额度使用超过100%的情况保留。
- 单条和批量计算使用完全相同的公式；反事实调整原始字段后，必须重新调用 `build_features`，不能直接手改衍生字段。

## 划分与读取

| 文件 | 行数 | 用途 |
|---|---:|---|
| `data/processed/train.csv` | 18,000 | 模型训练、交叉验证及预处理拟合 |
| `data/processed/prob_cal.csv` | 3,000 | 独立概率校准 |
| `data/processed/conf_cal.csv` | 3,000 | 独立共形预测校准 |
| `data/processed/validation.csv` | 3,000 | 决策策略选择及参数调试 |
| `data/processed/test.csv` | 3,000 | 配置冻结后的最终统一实验 |

所有CSV都保留原始25列，包括ID、人口属性和y。原始金融输入通过 `build_features` 得到；不能直接把整张CSV喂给分类器。

固定算法：原始数据先按ID升序；使用Scikit-learn分层随机划分，每次种子42，依次分出Test=10%、Validation=剩余1/9、Conf-Cal=剩余1/8、Prob-Cal=剩余1/7，其余为Train。最终各文件按ID升序存储。精确字节哈希及软件版本写入 `split_manifest.json`；多人协作时优先使用已提交的五份CSV与清单，不能重新自行划分。

```python
from src.data import load_split
from src.features import build_features

train = load_split("train")
X_train = build_features(train)
y_train = train["y"].to_numpy()
ids = train["ID"].to_numpy()
groups = train[["SEX", "AGE", "EDUCATION", "MARRIAGE"]]
```

`load_split(name, root=None)` 默认根据模块位置定位项目根目录，不依赖个人电脑的绝对路径。允许的name为 `train`、`prob_cal`、`conf_cal`、`validation`、`test`。每次读取验证该CSV的清单哈希和基本字段。

```bash
python -m src.data --prepare
python -m src.data --verify
```

`--prepare` 首次下载/转换/审计并建立划分；已有划分默认验证而不改写。只有全组明确协调重置数据时，才使用 `--overwrite`。

本模块没有拟合缺失值填补、标准化、分箱边界或目标编码等统计量。下游如需这些处理，只能在Train上fit，再transform其他四份数据。正式EDA以Train为基础；测试数据不得用于决定特征、阈值、超参数或主要实验设定。

