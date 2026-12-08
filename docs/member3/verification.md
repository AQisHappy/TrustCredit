# 成员3集成验证记录

## 完整测试

2026年12月8日，在成员1仓库基线eacd69f之上执行 `python -m pytest -q`，结果为98项测试通过、29项子测试通过。使用Python 3.14.7，顶层依赖遵循原仓库requirements.txt，未修改锁定依赖文件。

保留并运行成员1原有测试；新增测试覆盖成员3的共形边界、四策略、损失手算和配置往返，以及跨成员共形阈值、精确平局行为及打乱ID顺序后的公平性对齐。

## 数据校验

执行 `python -m src.data --verify` 通过。五份数据分别为18000、3000、3000、3000、3000条，字节哈希、字段、标签统计和ID独立性通过原模块核验。数据和原参考模型未修改。

## 模拟流程

执行 `python -m scripts.run_experiments --demo` 通过，生成4行比较、60行敏感性分析和3张图。全部输入为模拟概率与标签，结果目录已忽略提交，不能作为真实信用实验结论。

## 真实参考Validation联调

执行 `python -m scripts.member3_reference_validation` 通过。读取成员1冻结参考模型，Conf-Cal独立校准、Validation评价，两个子集均为3000人；不训练模型、不计算新的Test实验。模型和特征代码哈希通过原冻结记录核验，共形阈值与原记录一致。

输出包含4行比较、60行敏感性分析、12000行逐客户决策和76行公平性审计。总体审核率、FPR和FNR已在两个模块之间核对一致；三元动作比例之和为1。覆盖率图已检查标题、标注与布局。

参考输出在results/member3_reference_validation，标记来源member1_reference_validation和not_team_final。未生成正式artifacts/conformal_config.json或results/decision_comparison.csv。参考结果说明见report/member3_reference_validation.md。

## 仍需成员2和全组完成

正式模型加载、predict_risk的真实接口联调、全组模型冻结和最终Test实验仍待成员2交付。现有参考模型联调不能替代该阶段。
