# 成员3后续交接与真实实验

## 成员1已交付与成员2待交付的内容

| 来源 | 需要提供 | 用途 |
|---|---|---|
| 成员1 已交付 | 五份固定划分及样本ID、标签字段名、schema | 已接入；ID字段为ID，标签字段为y |
| 成员2 | 冻结的概率校准后核心模型、模型版本、predict_risk接口 | 生成各子集相同口径的违约概率 |
| 成员2 | 对应模型只在Train训练、在Prob-Cal概率校准的说明 | 确认Conf-Cal独立 |
| 全组 | 第二天的模型与主要参数冻结记录 | 在接触Test前锁定分析设定 |

最简交接是成员2直接提供符合接口约定的 `conf_cal_predictions.csv`、`validation_predictions.csv` 和冻结后才生成的 `test_predictions.csv`。成员3无须先拿到全部特征即可工作。

## 生成概率的可选适配器

将成员2的模型模块及其依赖合入统一项目后，可运行以下命令。成员1已确认ID列为ID、标签列为y；文件名应按实际交付核对；不得据此重新划分数据。`main_v1` 应替换为真实冻结模型的哈希或可追踪版本。

```powershell
python -m scripts.export_predictions --input data/processed/conf_cal.csv --output data/predictions/conf_cal_predictions.csv --id-column ID --label-column y --model-id main_v1 --split conf_cal
python -m scripts.export_predictions --input data/processed/validation.csv --output data/predictions/validation_predictions.csv --id-column ID --label-column y --model-id main_v1 --split validation
```

适配器读取成员2的 `src.model.predict_risk(X_raw, model_name="main")`；不训练模型，不做特征工程，不拟合预处理。它删除显式指定的ID和标签以及默认人口属性列，再由统一模型接口处理原始金融特征。如果实际字段规范不同，应核对schema后适配。

## 非测试阶段检查

```powershell
python -m scripts.run_experiments --conf-cal data/predictions/conf_cal_predictions.csv --evaluation data/predictions/validation_predictions.csv --split validation
```

输出只进入 `results/validation/`。检查四种预测集合、各策略人数之和、损失计算、覆盖率与审核率；将模型版本和主参数写入全组冻结记录。主实验alpha固定0.1，其余alpha只用于敏感性分析。

## 冻结后的最终实验

确认全组已冻结模型、主要策略与实验设定后，由统一测试阶段生成Test概率：

```powershell
python -m scripts.export_predictions --input data/processed/test.csv --output data/predictions/test_predictions.csv --id-column ID --label-column y --model-id main_v1 --split test
python -m scripts.run_experiments --conf-cal data/predictions/conf_cal_predictions.csv --evaluation data/predictions/test_predictions.csv --split test --confirm-model-frozen
```

`--confirm-model-frozen` 是对实际冻结过程的声明，不是程序自动完成了模型审计。程序会记录输入文件与实验配置SHA256；结果覆盖前应自行归档已有正式实验目录，避免丢失已确认的实验记录。不要根据Test结果修改主参数后反复运行挑选结论。

最终生成：`artifacts/conformal_config.json`、`results/decision_comparison.csv`、`results/sensitivity_analysis.csv`、`results/customer_decisions.csv`、`results/run_manifest.json` 和 `results/figures/` 的三张图。

## 成员4和成员5的调用

应用启动时加载一次真实配置：

```python
from src.uncertainty import configure_conformal
from src.decision import decide
configure_conformal(path="artifacts/conformal_config.json")
out = decide(main_model_probabilities, strategy="S3")
```

成员4对候选情景重新调用统一模型获得概率后，再调用成员3接口。修改情景不触发重新共形校准；共形的边际覆盖保证来自原始交换性设定，不直接保证经过搜索挑选的反事实候选也有同样覆盖率。

成员5可展示 `probability`、`prediction_set` 和 `decision`；审核客户保留独立类别。公平性审计使用逐客户决策按ID合并，不能按两个文件当前行号直接拼接。

## 报告和答辩待补

以真实结果补全E4、E5、E6的表格、结论及解释，重点比较审核率与自动决策准确率的共同变化。若S3成本高于S2，应如实报告并分析策略约束与审核成本。最终PPT应替换为真实图表，不能使用模拟图表作为课程实验结果。
