# 成员3不确定性量化与金融决策

本模块已接入成员1的数据仓库，负责Split Conformal、四种决策策略、金融成本评价及E4至E6实验。核心算法只接收正类概率，不自行训练模型或划分数据。

## 运行

从仓库根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.run_experiments --demo
.\.venv\Scripts\python.exe -m scripts.member3_reference_validation
```

模拟结果进入 `results/demo/`，不纳入版本控制。最后一个命令使用成员1提供的已冻结参考模型，在Conf-Cal校准、Validation评价，结果进入 `results/member3_reference_validation/`。参考结果用于跨成员联调，不是成员2正式模型的最终Test实验，也不会填充正式共形配置。无需重新训练参考模型。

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

## 正式模型接入

成员2提供冻结的概率校准后核心模型及预测接口后，用 `scripts.export_predictions` 生成Conf-Cal和Validation概率CSV。字段为 `sample_id,y_true,probability,model_id,split`。同一模型版本贯穿所有子集，禁止重新划分数据。

下面的 `python` 指当前虚拟环境中的Python；也可统一替换为 `.\.venv\Scripts\python.exe`。

```powershell
python -m scripts.export_predictions --input data/processed/conf_cal.csv --output data/predictions/conf_cal_predictions.csv --id-column ID --label-column y --model-id MODEL_HASH --split conf_cal
python -m scripts.export_predictions --input data/processed/validation.csv --output data/predictions/validation_predictions.csv --id-column ID --label-column y --model-id MODEL_HASH --split validation
python -m scripts.run_experiments --conf-cal data/predictions/conf_cal_predictions.csv --evaluation data/predictions/validation_predictions.csv --split validation
```

冻结后再由全组统一生成Test概率并执行 `--split test --confirm-model-frozen`。此时才生成 `artifacts/conformal_config.json` 与正式results文件。配置缺失时报错，绝不自动使用模拟或成员1参考配置。

## 文件与状态

- [接口和指标约定](interface_contract.md)
- [分阶段任务清单](stages.md)
- [后续交接](handoff.md)
- [Fork协作步骤](fork_workflow.md)
- [验证记录](verification.md)
- 参考Validation结果说明：`report/member3_reference_validation.md`
- 方法章节：`report/member3_methods.md`
- 结果写作框架：`report/experiments_pending.md`
- 答辩六页提纲：`report/member3_defense_outline.md`
- 主要参数：`config/member3_experiment.json`

本次适配保留成员1的数据、参考模型、参考实验和锁定依赖。原独立工作包仍保存在上一级TrustCredit目录；用于Fork和PR的Git工作区是本仓库。
