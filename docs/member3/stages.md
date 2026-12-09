# 成员3分阶段完成记录

成员3工作于2026年12月9日完成正式模型阶段，当前结果可供成员4和成员5接入。

| 阶段 | 完成内容 | 交付入口 |
|---|---|---|
| 第一阶段 已完成 | 接口、指标分母、成本假设与主参数 | config/member3_experiment.json和interface_contract.md |
| 第二阶段 已完成 | Split Conformal、四策略、成本评价与边界测试 | src/uncertainty.py和src/decision.py |
| 第三阶段 已完成 | 模拟实验、成员1参考Validation和ID公平性接口 | scripts/run_experiments.py及独立参考目录 |
| 第四阶段 已完成 | 成员2分支合入、Python 3.11.15锁定环境、9文件核验 | 成员2冻结模型、111项测试及29项子测试 |
| 第五阶段 已完成 | 真实Conf-Cal、策略冻结、Test单次实验、E4至E6及正式公平性 | artifacts/member3_freeze.json和results/ |
| 第六阶段 已完成 | 真实结果章节、六页答辩内容与后续交接 | report/member3_results.md、member3_slides.md和handoff.md |

Test为3000人，共形覆盖率90.03%。默认总模拟成本S0为2320、S1为1617、S2为597.4、S3为1047。S2和S3审核率分别为97.57%与43.17%，结论需要结合审核负担解释。

正式结果已生成，不再等待成员2。后续全组工作为成员4反事实优化、成员5前端及系统联调、全组报告与PPT汇总；六页答辩内容可直接用于汇总，不代表已经制作全组最终PPT文件。
