# 成员3正式模型联调与系统交接

## 已接入的上游

成员1固定数据与特征规范沿用主仓库版本。成员2的feature/model已合入feature/decision，使用artifacts/main_model.joblib的已校准HGB及artifacts/lr_model.joblib的已校准LR。模型、特征、训练代码和requirements.lock.txt保持原冻结字节。

## 运行环境

正式接口要求Python 3.11和requirements.lock.txt的全部版本。本机环境为.venv311，调用 `.\.venv311\Scripts\python.exe`；原3.14环境不用于正式模型。模型加载会检查9个文件哈希及完整锁定包版本。

## 冻结与复现

```powershell
.\.venv311\Scripts\python.exe -m scripts.member3_checkout
.\.venv311\Scripts\python.exe -m scripts.member3_pipeline --stage verify
```

该命令校验成员2模型、成员3策略、校准器、输入与配置。首次复现正式实验时，应在新的干净克隆中归档已有成员3运行记录和结果，记录复现原因，再按freeze、final顺序运行。不要覆盖既有冻结记录后挑选有利结果。

freeze阶段只读取Conf-Cal和Validation，保存artifacts/conformal_config.json及artifacts/member3_freeze.json。final阶段核对哈希后读取Test，不重新拟合校准器。运行事件位于results/member3/run_events.jsonl，最终输入与输出哈希位于completion.json。

## 成员4调用

```python
from src.model import predict_risk
from src.uncertainty import predict_set, configure_conformal
from scripts.member3_pipeline import checked_freeze
from src.decision import decide

# 在应用启动时验证并加载一次。
record, calibrator = checked_freeze()
configure_conformal(calibrator)
p_main = predict_risk(raw_candidates, model_name="main")
p_lr = predict_risk(raw_candidates, model_name="lr")
sets = predict_set(p_main)
out = decide(p_main, strategy="S3")
```

候选情景通过统一模型接口重新计算衍生特征。核心模型的共形校准器只用于核心模型概率，不能用于LR概率；不为每个候选重新校准。LR仅按成员4定义的风险阈值检查跨模型一致性。共形边际保证不直接推广到搜索挑选后的反事实候选。

## 成员5调用

`decide`按输入顺序返回probability、prediction_set及decision。标签为LOW_RISK、REVIEW、HIGH_RISK，概率内部为0至1。缺少正式共形配置时报错，不自动使用模拟配置。应用启动后保持同一冻结模型与校准器。

机构总览可读取results/decision_comparison.csv；敏感性图读取results/figures中的financial_loss.png、coverage_review.png、review_error.png。模型预测、个人解释和反事实接口仍分别由成员2、4负责。

## 成员1公平性衔接

results/team_predictions_test.csv是每客户每策略一行的完整Test长表，使用原始ID；results/fairness_team_final.csv及fairness_team_final_gaps.csv是正式策略审计。保留原results/fairness.csv中的参考模型审计，避免混淆来源。REVIEW独立统计，不视为拒绝。按ID合并，不按文件行号拼接。

## 报告与答辩

方法章节见report/member3_methods.md，真实结果章节见report/member3_results.md，六页答辩内容见report/member3_slides.md。全组前端、反事实搜索和整体部署由对应成员继续集成；成员3交付不代表全组系统已经完成。
