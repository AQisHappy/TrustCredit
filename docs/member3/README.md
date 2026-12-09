# 成员3不确定性量化与金融决策

本模块已接入成员1的数据仓库，负责Split Conformal、四种决策策略、金融成本评价及E4至E6实验。核心算法只接收正类概率，不自行训练模型或划分数据。

## 环境与验证

成员2的正式接口要求Python 3.11及完整锁定依赖。原有3.14环境保留，正式联调使用独立的 `.venv311`。在已安装Python 3.11的电脑上执行：

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv311\Scripts\python.exe -m pip check
.\.venv311\Scripts\python.exe -m scripts.member3_checkout
.\.venv311\Scripts\python.exe -m pytest -q
```

不修改成员2冻结的源文件、模型、特征代码或锁定依赖以绕过校验。`verified_record` 会检查环境及9个文件哈希。

## 接口

```python
from src.uncertainty import SplitConformal, configure_conformal, predict_set
from src.decision import decide, evaluate_policy, policy_table

cal = SplitConformal(alpha=0.1).fit(p_conf, y_conf)
configure_conformal(cal)
sets = predict_set(p_customers)
out = decide(p_customers, strategy="S3")
metrics = evaluate_policy(y_eval, p_eval, strategy="S3")
# 直接传入成员1的audit_fairness，保留原始ID类型和顺序。
predictions = policy_table(ids, p_eval, calibrator=cal, source="team_final", model=model_id)
```

三个统一接口与任务书一致。多模型实验推荐使用独立 `DecisionEngine` 实例。概率必须是一维P(y=1)，二维predict_proba需显式取正类列。`decision` 标签固定为LOW_RISK、REVIEW、HIGH_RISK。

`policy_table` 输出每客户每策略一行，含 `ID,strategy,probability,prediction_set,decision,source,model`，可直接接入成员1的 `audit_fairness`。实验脚本的逐客户CSV同时保留sample_id和ID。

S2精确平局按正常管理、高风险管理、审核排序，与成员1参考实现一致。阈值和共形集合采用任务书规定的等号边界。默认成本5/1/0.2；审核误判敏感性采用对称标签翻转的期望损失，S2按各情景更新期望审核成本。

## 正式实验流程

已接入成员2的 `feature/model` 分支。正式流程直接调用 `src.model.predict_risk`；无需重训模型或重新划分数据。

先提交实现、配置和测试，确保Git工作区干净，再依次运行：

```powershell
.\.venv311\Scripts\python.exe -m scripts.member3_pipeline --stage freeze
.\.venv311\Scripts\python.exe -m scripts.member3_pipeline --stage verify
.\.venv311\Scripts\python.exe -m scripts.member3_pipeline --stage final
```

freeze阶段只读取Conf-Cal和Validation，生成正式共形配置、Validation结果及 `artifacts/member3_freeze.json`；保存模型、代码、配置和输入哈希后才允许进入final。final阶段加载已冻结的共形校准器，验证哈希后读取Test，不重新校准、不选择主参数。

最终输出包括 `results/decision_comparison.csv`、`results/sensitivity_analysis.csv`、`results/team_predictions_test.csv`、`results/fairness_team_final.csv` 和 `results/member3/completion.json`。完整运行事件保存在 `results/member3/run_events.jsonl`。已完成的正式结果会阻止重复覆盖；需要重跑时应先归档并说明原因，不能挑选有利结果。

主要参数固定alpha=0.1、成本5/1/0.2，敏感性网格预先指定。正式Test已完成一次，输出覆盖3000人；全组前端与反事实功能仍由对应成员集成。

模拟入口 `python -m scripts.run_experiments --demo` 与成员1参考Validation入口仍可用于演示，其结果与正式输出分开。外部概率CSV适配器 `scripts.export_predictions` 保留供其他工具使用。

## 文件与状态

- [接口和指标约定](interface_contract.md)
- [分阶段任务清单](stages.md)
- [后续交接](handoff.md)
- [Fork协作步骤](fork_workflow.md)
- [验证记录](verification.md)
- 参考Validation结果说明：`report/member3_reference_validation.md`
- 方法章节：`report/member3_methods.md`
- 正式结果章节：`report/member3_results.md`
- 答辩六页内容：`report/member3_slides.md`
- 主要参数：`config/member3_experiment.json`

本次适配保留成员1的数据、参考模型、参考实验和锁定依赖。原独立工作包仍保存在上一级TrustCredit目录；用于Fork和PR的Git工作区是本仓库。

## 本次正式结果

111项测试及29项子测试通过。共形覆盖率90.03%，S3总模拟成本1047，较S0的2320降低54.87%；S2成本597.4但审核率97.57%，S3审核率43.17%。完整结果及局限见正式报告。
