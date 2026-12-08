"""Generate member 1 report chapters from persisted real experiment results."""
from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]

def mdtable(frame,percent=()):
    frame=frame.copy()
    for c in percent:
        frame[c]=frame[c].map(lambda v:f"{v:.2%}" if pd.notna(v) else "未定义")
    for c in frame:
        if pd.api.types.is_float_dtype(frame[c]):
            frame[c]=frame[c].map(lambda v:f"{v:.4f}" if pd.notna(v) else "未定义")
    head="| "+" | ".join(frame.columns)+" |\n|"+"|".join(["---"]*len(frame.columns))+"|\n"
    return head+"\n".join("| "+" | ".join(map(str,row))+" |" for row in frame.itertuples(index=False,name=None))

def main():
    d=pd.read_csv(ROOT/"data/processed/train.csv")
    f=pd.read_csv(ROOT/"results/fairness.csv")
    s=json.loads((ROOT/"results/reference_audit_summary.json").read_text())
    policy=pd.read_csv(ROOT/"results/reference_policy_summary.csv")
    ab=pd.read_csv(ROOT/"results/feature_ablation_validation.csv")
    sex=f[f.group=="SEX"]
    age=f[(f.group=="AGE_GROUP")&f.strategy.isin(["S0","S3"])]
    show=["strategy","group_value","n","n_default","actual_default_rate","fpr","fnr","review_rate","high_risk_rate","is_unstable"]
    overall=f[f.group=="OVERALL"]
    overallcols=["strategy","n","fpr","fnr","low_risk_rate","review_rate","high_risk_rate","automatic_fpr","automatic_fnr"]
    rates=["actual_default_rate","fpr","fnr","review_rate","high_risk_rate"]
    eda=pd.read_csv(ROOT/"results/eda/02_limit_default.csv")
    edas=pd.read_csv(ROOT/"results/eda/03_recent_delay_default.csv")
    text=f"""# 成员一研究报告：数据治理、特征工程与公平性审计

本文件可合并至全组报告第3章、第8章的公平性部分及第9章局限性部分。
本交付中的 `fairness.csv` 来自真实UCI数据上的固定配置参考实验，来源列为 `reference_audit`。
由于尚未取得成员2、3的最终集成模型，本报告不宣称这些数值就是小组最终系统结果。
参考模型、概率校准、共形校准、逐客户预测、配置与哈希均已留存；团队接入后应按相同口径生成新版本。

## 3. 数据集与金融特征

### 3.1 数据来源与研究边界

使用 UCI Default of Credit Card Clients（数据集350）。原始Excel包含30,000名客户、23个解释变量、ID及次月违约标签。
数据涉及2005年中国台湾地区信用卡客户，金额单位为NT$。标签1表示次月违约，0表示未违约。
全量数据中未违约23,364人、违约6,636人，违约率22.12%。该样本不能代表当前市场或不同地区的风险分布。

来源：[UCI数据页](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)，
引用：Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. DOI:10.24432/C55S3H。
数据采用CC BY 4.0，保留源Excel、统一CSV和来源声明。

### 3.2 数据治理与编码规则

原始标签 `default payment next month` 统一为 `y`，保留原金融字段名；月份顺序为1=2005年9月，6=4月。
近期状态字段沿用源文件 `PAY_0`，随后是 `PAY_2` 至 `PAY_6`，不擅自改成PAY_1。
本数据没有缺失值和重复ID。除ID外完全相同的完整记录有35条（以duplicated的后续出现次数计），仍保留全部30,000条记录。
这些不同ID的相同内容可能分布在不同子集中，构成潜在的评估乐观偏差；本项目遵守指定的分层随机划分，未另行改为按特征分组划分。

负数账单保留为原始财务数值；衍生的使用率仅对账单正部计算。
还款状态中的-2、-1、0都保留；UCI网页明确解释-1及正数逾期编码，对-2、0未提供同等明确说明，本报告不为其编造语义。
教育和婚姻的未文档化编码保留并单独标记，不按正常类别强制填充。
类型、编码频数、极值和异常检查的完整记录见 `results/data_quality.json`。
无缺失填补、标准化、缩尾或分位数分箱等全数据统计拟合。参考逻辑回归的标准化只在Train拟合。

### 3.3 五份独立数据与防泄漏

采用标签分层随机划分，每次随机划分均固定seed=42。先从全量取3,000条Test，再依次从剩余记录取3,000条Validation、3,000条Conf-Cal、3,000条Prob-Cal，剩余18,000条作为Train。
各子集按ID排序保存，排序不改变所属子集。五份CSV均保留ID、y和人口属性，模型输入由统一特征函数筛选。
划分清单记录各文件SHA-256、样本数、标签比例和ID归属；已有划分在再次运行时核验而非自动替换。

| 数据 | 数量 | 唯一用途 |
|---|---:|---|
| Train | 18,000 | 拟合模型、预处理及训练内验证 |
| Prob-Cal | 3,000 | 拟合Sigmoid概率校准器 |
| Conf-Cal | 3,000 | 计算共形分位数 |
| Validation | 3,000 | 非测试集对照、调试与策略选择 |
| Test | 3,000 | 配置冻结后统一评估 |

模型与参数先按计划配置，Test加载前写入 `artifacts/reference/frozen_run.json`。
Test不参与模型拟合、概率校准、共形分位数计算、特征选择或阈值选择。

### 3.4 训练集探索分析

以下6张EDA图仅使用Train（n={len(d):,}），图表源汇总同时保存为CSV。
训练集违约率为{d.y.mean():.2%}。额度最低分箱违约率为{eda.iloc[0].default_rate:.2%}，最高分箱为{eda.iloc[-1].default_rate:.2%}，
这是样本内关联，不能解释为增加额度会降低违约风险。
近期还款状态与风险的关系见下表；高状态编码的样本量较小，比例波动需谨慎解释。

{mdtable(edas,percent=['default_rate'])}

![图1 训练集标签分布](../results/figures/01_target_balance.png)

![图2 信用额度与违约率](../results/figures/02_limit_default.png)

![图3 近期还款状态与违约率](../results/figures/03_recent_delay_default.png)

![图4 性别、年龄组的实际违约率](../results/figures/04_group_default.png)

![图5 金融特征Spearman相关性](../results/figures/05_financial_correlation.png)

图5采用Spearman相关系数降低极端金额对线性相关度量的影响。金融行为特征间存在相关性，重要性和系数解释应结合共线性。

![图6 六个月账单与还款分布](../results/figures/06_history_distribution.png)

图6采用对称对数坐标保留负账单展示能力。箱线图隐藏离群点标记以避免遮挡，并未删除任何离群样本。
全部金额的极值、分位数和负数计数见 `results/eda/06_history_summary.csv`。

### 3.5 统一特征工程与E1对照

19个原始金融特征为：信用额度1个、还款状态6个、账单6个、还款金额6个。
ID、y、SEX、AGE、EDUCATION和MARRIAGE均不进入模型输入。
令 L=LIMIT_BAL，B_i=max(BILL_AMTi,0)，P_i=PAY_AMTi，则新增特征如下：

| 特征 | 固定计算定义 |
|---|---|
| recent_utilization | B_1 / L |
| avg_utilization | mean(B_1,...,B_6) / L |
| max_delay | max(0, PAY_0, PAY_2,...,PAY_6) |
| delay_count | 六个月状态>0的数量 |
| avg_payment | mean(P_1,...,P_6) |
| payment_bill_proxy | mean(P_1,...,P_6) / max(mean(B_1,...,B_6), 1 NT$) |

最后一项采用固定1 NT$分母下限防止零账单除零，未通过全量数据估计平滑参数，也不截断比值上限。
该指标只是账单规模与历史还款的代理，不是实际应还账单的偿付率。
缺失字段、非数值、NaN、无穷大和非正额度输入均明确报错。
`build_features`是无状态函数，支持单条和批量，并固定输出25列顺序。
反事实方案仅改变允许修改的原始字段，随后重算全部衍生特征。

E1在Validation上比较相同模型与相同校准条件下的19/25特征输入，未据此更改预设核心模型：

{mdtable(ab)}

## 8. 群体公平性实验（E9）

### 8.1 真实参考实验与固定条件

参考核心模型为HistGradientBoosting，max_iter=150、max_leaf_nodes=15、learning_rate=0.1、early_stopping=False；
对照逻辑回归先在Train标准化，max_iter=1000。均只用Train训练，分别在独立Prob-Cal上进行Sigmoid校准。
共形校准只使用Conf-Cal，alpha=0.1，采用第ceil((n+1)(1-alpha))个非一致性分数。
得到q={s['conformal_q']:.6f}，测试边际覆盖率{s['coverage']:.2%}，平均集合大小{s['mean_set_size']:.4f}。
该覆盖率不表示每个个体或每个群体都具有90%的正确率。

S0采用0.5阈值；S1采用成本阈值1/6；S2选择三种期望成本最小的决策；
S3只有共形单元素集合与成本阈值结论一致时自动管理，其余进入REVIEW。
成本配置C_FN=5、C_FP=1、C_H=0.2。模型、alpha和策略参数均未根据测试结果调整。

{mdtable(policy)}

上表为归一化模拟成本，沿用人工审核后判断正确的假设；没有观察到真实人工审核效果。
该辅助实验用于支撑成员一审计，未覆盖成员三要求的完整人工审核误差和成本敏感性实验。

### 8.2 指标、分母与稳定性

采用SEX、固定年龄段<30/30–39/40–49/50–59/60+，并补充EDUCATION和MARRIAGE。
预测通过ID一对一关联，每个策略必须完整覆盖评估样本；不依赖行顺序匹配。
同一模型的预测违约率统一按p>=0.5计算，与策略HIGH_RISK率分别报告。

- 实际违约率：本组y=1数量/本组人数。
- FPR：本组真实未违约且被判HIGH_RISK数量/本组全部真实未违约人数。
- FNR：本组真实违约且被判LOW_RISK数量/本组全部真实违约人数。
- 正常、审核、高风险管理率：各自决策数量/本组人数，三者合计为1。
- automatic_fpr/fnr：剔除REVIEW后在自动决策样本内计算，分母另列。
- classifier_fpr/fnr：不使用策略标签，单独用0.5概率阈值计算分类错误率。

REVIEW不当作拒绝或放行，FPR/FNR降低可能来自更多转人工；必须同时观察审核率与自动决策覆盖率。
分母为0时输出NaN（CSV空单元），不以0伪装完美表现。
本组n<100，或违约/未违约任一类别n<30时，标注is_unstable并提供原因。
自动决策子集中任一真实类别不足30人时也标记，stability_note区分原群体与自动子集的支持不足。
这些阈值是预先规定的展示规则，不代表统计显著性检验。

### 8.3 总体与群体结果

总体指标：

{mdtable(overall[overallcols],percent=overallcols[2:])}

S2将2,927/3,000人（97.57%）转交审核，自动决策仅73人、其中违约10人。
其automatic_fnr为2/10=20%，支持不足，总体行也标记is_unstable=True；不能将低全组FNR解释为自动识别能力的大幅提升。
S3审核率43.17%，其中70.18%的实际违约客户进入审核。S3全组FNR为23.34%，与S1相同；
在自动决策违约客户中，155/198被放行，automatic_fnr=78.28%，高于S0的67.32%。
自动子集构成已发生变化，三元机制的价值应同时结合审核覆盖与成本评价，不能宣称自动风险识别全面改善。

性别组（同一组样本量在不同策略下相同）：

{mdtable(sex[show],percent=rates)}

![图7 不同性别的错误率与审核率](../results/figures/07_fairness_sex.png)

年龄组主要对照S0/S3：

{mdtable(age[show],percent=rates)}

![图8 不同年龄组的错误率与审核率](../results/figures/08_fairness_age.png)

全部策略和所有人口组见 `results/fairness.csv`；所有观察组的最大减最小描述差值见 `results/fairness_gaps.csv`。
差值保留includes_unstable_group警告，未据此删除小群体；图中的星号提示该组某项类别或自动样本支持不足。
审核率差异表示审核资源负担及自动决策机会差异，不能直接推断歧视或认定某个策略更公平。
不同群体基础违约率不同，预测率、FPR和FNR应结合解释，不能只选择有利的一个指标。

## 9. 局限与协作交接

1. 这是单一历史地区样本，无时间外、地区外或现实生产验证。
2. 随机分层划分保留了不同ID但内容相同的记录，相关性可能影响交换性与独立性假设。
3. 排除人口属性不消除金融变量中的代理信息，不构成无偏保证。
4. 小群体结果波动较大；未声称统计显著，也未以描述差值推断因果。
5. 三元决策未观察人工审核最终结果；低自动错误率不能替代全流程公平性评价。
6. 当前结果来自真实参考模型。成员2、3最终模型与决策输出接入后，应重新审计并明确结果版本，不能拼接不同模型结果。

集成输入要求、函数使用与复现命令见仓库README及 `report/fairness_methodology.md`。
数据字典见 `report/data_dictionary.md`；机器可读字段、单位及有效编码见 `data/schema.json`。
"""
    (ROOT/"report/member1_report.md").write_text(text,encoding="utf-8")
    print("Wrote report/member1_report.md from real data and saved results.")

if __name__=="__main__": main()
