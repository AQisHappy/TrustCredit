# 成员3分阶段任务清单

完成日期为2026年12月8日。本次完成独立于真实数据及训练模型的开发工作；成员1数据已接入，全组正式实验须等待成员2的冻结模型。

## 第一阶段 接口与数学约定 已完成

- 明确概率输入、共形分位数、三种管理动作及四种策略。
- 固定主实验alpha=0.1、成本5/1/0.2，不根据Test选择参数。
- 定义错误率分母、全审核或缺失类别时NaN的含义。
- 明确审核错误率敏感性使用对称标签误判模型。

交付：`config/member3_experiment.json`、`docs/member3/interface_contract.md`。

## 第二阶段 核心算法与边界验证 已完成

- 实现Split Conformal校准、预测集合、JSON保存和加载。
- 实现S0、S1、S2、S3及总成本和其他指标。
- 提供任务书要求的三个统一函数接口。
- 30项测试通过，覆盖空集、双类别、单样本、无穷阈值、缺失校准配置、成本边界、损失手算与JSON往返等。

交付：`src/uncertainty.py`、`src/decision.py`、`tests/test_member3.py`。

## 第三阶段 实验脚本与模拟演示 已完成

- 统一的模拟和真实概率实验入口。
- 四策略比较、九组成本组合、三组alpha、三组审核错误率。
- 自动输出CSV、逐客户决策、三张图与来源记录。
- 输入检查包括合法概率、二元标签、样本ID唯一、Conf-Cal与评价集不重叠及模型版本一致。
- 模拟结果与真实路径分离，正式配置不会由模拟实验填充。

交付：`scripts/`、`results/demo/`。模拟演示只用于验证流程，不能当作E4至E6的真实数据结论。

## 第四阶段 报告与交接材料 已完成可预写部分

- 引言、共形相关工作、数学模型、成本推导、策略和审核误判假设。
- 正式结果写作框架、答辩六页内容及讲稿提纲。
- 成员1、2输入清单，Validation联调与冻结后Test运行步骤。
- 成员4、5调用说明与公平性审计所需的逐客户结果格式。

交付：`report/`、`docs/member3/handoff.md`、`docs/member3/README.md`。

## 第五阶段 真实校准与最终研究 等待成员2冻结模型

以下任务目前不能声称完成：

- 使用成员2冻结的已校准核心模型，在独立Conf-Cal上生成真实 `artifacts/conformal_config.json`。
- 以成员2正式模型在统一Validation上联调，并留下全组模型与参数冻结记录。
- 冻结后统一运行Test，生成正式 `decision_comparison.csv`、`sensitivity_analysis.csv` 和图表。
- 联合成员1完成各群体的三元决策统计。
- 用真实结果完成研究结论、最终PPT与全组系统联调。

成员1的数据已接入，参考模型可在Validation上联调。成员2交付正式模型后，从 `docs/member3/handoff.md` 的操作步骤继续即可。

## 成员1交付后的集成阶段 已完成

已接入成员1数据、对齐ID与S2平局约定，98项测试及29项子测试通过。已完成真实参考模型的Conf-Cal及Validation联调并生成独立结果；详见verification.md和report/member3_reference_validation.md。
