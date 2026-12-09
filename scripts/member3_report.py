"""Write member 3's report and slide content from actual frozen-run outputs."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def table(frame, columns, percent=()):
    lines = ["| " + " | ".join(title for _, title in columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    for _, row in frame.iterrows():
        values = []
        for name, _ in columns:
            v = row[name]
            values.append("未定义" if pd.isna(v) else f"{v:.2%}" if name in percent
                          else f"{v:.4f}" if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main():
    completion = json.loads((ROOT / "results/member3/completion.json").read_text(encoding="utf-8"))
    freeze = json.loads((ROOT / "artifacts/member3_freeze.json").read_text(encoding="utf-8"))
    comp = pd.read_csv(ROOT / "results/decision_comparison.csv")
    sens = pd.read_csv(ROOT / "results/sensitivity_analysis.csv")
    audit = pd.read_csv(ROOT / "results/fairness_team_final.csv")
    columns = [("strategy", "策略"), ("total_loss", "总成本"), ("average_loss", "平均成本"),
               ("false_low_rate", "错误放行率"), ("false_high_rate", "错误高风险率"),
               ("review_rate", "审核率"), ("automatic_accuracy", "自动准确率")]
    percents = ("false_low_rate", "false_high_rate", "review_rate", "automatic_accuracy")
    strategy_table = table(comp, columns, percents)
    s3 = comp.set_index("strategy").loc["S3"]
    s0 = comp.set_index("strategy").loc["S0"]
    cost = sens[sens.experiment.eq("cost")]
    winners = cost.loc[cost.groupby(["c_fn", "c_review"]).total_loss.idxmin()].sort_values(["c_fn", "c_review"])
    alpha = sens[sens.experiment.eq("alpha") & sens.strategy.eq("S3")].sort_values("alpha")
    error = sens[sens.experiment.eq("review_error")].pivot(index="review_error", columns="strategy", values="total_loss").reset_index()
    alpha_table = table(alpha, [("alpha", "alpha"), ("coverage", "覆盖率"), ("review_rate", "审核率"), ("total_loss", "总成本")], ("coverage", "review_rate"))
    winner_table = table(winners, [("c_fn", "漏判成本"), ("c_review", "审核成本"), ("strategy", "最低成本策略"), ("total_loss", "总成本"), ("review_rate", "审核率")], ("review_rate",))
    error_table = table(error, [("review_error", "审核误判概率"), *[(s, s + "总成本") for s in ("S0", "S1", "S2", "S3")]], ("review_error",))
    group = audit[audit.strategy.eq("S3") & audit.group.eq("SEX")]
    fairness_table = table(group, [("group_value", "性别群体"), ("n", "人数"), ("fpr", "错误高风险率"),
                                  ("fnr", "错误放行率"), ("review_rate", "审核率")], ("fpr", "fnr", "review_rate"))
    report = f"""# 成员3正式金融决策与不确定性实验

## 实验设置与来源

本章使用成员2冻结的Sigmoid校准HGB核心模型。Train与Prob-Cal由成员2用于模型拟合和概率校准；成员3沿用成员1固定划分，在独立Conf-Cal的{freeze['n_conf_cal']}人上进行共形校准，并在Validation联调。主要参数及代码哈希保存后，再对Test的{completion['n_test']}人运行本章实验，未根据Test重新选择参数或训练模型。

主实验alpha=0.1，C_FN=5、C_FP=1、C_H=0.2，风险阈值tau=1/6，审核误判率为0。Conf-Cal阈值q={freeze['q']:.12f}。成本单位为归一化成本点；审核正确是基础模拟假设。来源标记为team_final。模型和策略冻结记录分别保存在artifacts/member2_freeze.json、artifacts/member3_freeze.json。

数学方法与推导见[成员3方法章节](member3_methods.md)。本次冻结由用户授权完成成员3实验，不代表所有成员已完成全组前端和反事实集成。

## E4 四种策略对照

{strategy_table}

主设定下共形实际覆盖率为{s3.coverage:.2%}，平均集合大小为{s3.average_set_size:.4f}，空集率为{s3.empty_set_rate:.2%}，双类别集率为{s3.double_set_rate:.2%}。四种策略的共形诊断来自同一个模型和校准器，因此这些数值相同；S0至S2不使用预测集合选择动作。

S3审核客户占全部客户的{s3.review_rate:.2%}。其中空集与双类别集占全部客户的{(s3.empty_set_rate+s3.double_set_rate):.2%}，其余{max(0, s3.review_rate-s3.empty_set_rate-s3.double_set_rate):.2%}来自单类别集合与金融阈值不一致。S3的审核并不完全等同于共形集合歧义。

S3相对S0的总模拟成本变化为{(s3.total_loss / s0.total_loss - 1):.2%}。比较S2和S3时需要同时查看审核率与自动决策人数：S2按三种动作的期望成本选择，S3增加共形集合与成本阈值一致的条件，二者没有相同的最优性目标。自动准确率只统计未审核客户，不能脱离审核率解读。

![金融成本比较](../results/figures/financial_loss.png)

## E5 成本与审核质量敏感性

C_FP固定为1，C_FN取2、5、10，审核费用取0.1、0.2、0.5，共九组组合。每组最低经验成本策略如下；所有四策略结果均保留在sensitivity_analysis.csv，最低成本标签只描述该测试情景，不用于重新选择主要参数。

{winner_table}

审核质量敏感性采用对称标签翻转假设：每名审核客户以epsilon概率被判为相反类别，额外期望损失为epsilon乘审核中真实违约人数的C_FN成本与真实正常人数的C_FP成本之和。S2在各epsilon情景下更新期望审核费用，S3规则保持不变。

{error_table}

![审核误判敏感性](../results/figures/review_error.png)

## E6 覆盖率与审核负担

{alpha_table}

alpha=0.1是预先指定的主实验。其他alpha从同一个Conf-Cal的排序分数取得阈值，仅用于敏感性分析。共形覆盖是交换性条件下的边际保证，不是每名客户90%的个体准确率，也不要求有限Test样本的经验比例恰好达到名义值。

![覆盖率与审核负担](../results/figures/coverage_review.png)

## 与成员1公平性审计的交接

每个策略覆盖Test全部ID，产生12000行策略长表，可供成员4和成员5继续使用。正式审计保存为fairness_team_final.csv，保留原成员1的reference_audit结果。

{fairness_table}

完整审计还包含年龄、学历及婚姻群体。群体指标须结合样本量、真实类别人数和is_unstable标记解读；以上差异不是因果或歧视结论。人工审核作为独立动作，没有被当作拒绝。总体FPR、FNR与审核率已在两个模块之间核对。

## 局限与结论

本实验给出指定成本和审核假设下的模拟比较。成本点不是货币损失，真实人工审核结果不可观测，审核容量也未建模。历史数据、重复金融画像及潜在分布变化限制外推；全组前端和反事实模块仍需独立集成验收。S3的意义应结合覆盖、审核负担与损失综合判断，不能预设其在每个情景下最优。

本次保留全部预先指定的敏感性结果。最终评价没有重新拟合共形校准器，运行事件、输入及输出哈希见results/member3目录及results/run_manifest.json。
"""
    (ROOT / "report/member3_results.md").write_text(report, encoding="utf-8", newline="\n")
    slides = f"""# 成员3答辩内容

## 第1页 从违约概率到管理动作

输入为成员2的校准违约概率，输出为正常管理、人工审核、高风险管理。研究问题为引入审核与不确定性是否降低模拟损失，以及这种变化需要多少审核资源。

## 第2页 共形预测与金融成本

使用s=1−P(y|x)，取第ceil((n+1)(1−alpha))个校准分数。Conf-Cal人数{freeze['n_conf_cal']}，alpha=0.1，q={freeze['q']:.6f}。成本5/1/0.2，对应二元阈值1/6。双类别集合与空集进入审核。

## 第3页 四种策略的真实Test结果

{strategy_table}

配图：results/figures/financial_loss.png。讲述S2与S3的审核率和成本共同变化，强调自动准确率的分母。

## 第4页 覆盖率与审核负担

{alpha_table}

配图：results/figures/coverage_review.png。90%是边际覆盖目标，不是单客户正确率；不根据这张图重新选择主alpha。

## 第5页 审核质量与适用边界

{error_table}

配图：results/figures/review_error.png。说明审核误判采用模拟期望值，成本不是现金金额，真实审核容量未建模。

## 第6页 交付与系统衔接

提供predict_set、decide、evaluate_policy与按ID输出的policy_table；真实模型、校准及策略均有冻结哈希。成员4使用相同核心模型与共形配置，成员5加载结果文件并独立展示REVIEW。全组系统和反事实验收不包含在成员3数学模块完成声明中。
"""
    (ROOT / "report/member3_slides.md").write_text(slides, encoding="utf-8", newline="\n")
    print("Wrote member3_results.md and member3_slides.md from actual final outputs")


if __name__ == "__main__":
    main()
