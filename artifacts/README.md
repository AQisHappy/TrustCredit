# 冻结模型与共形校准配置

成员2的main_model.joblib、lr_model.joblib、rf_model.joblib由member2_freeze.json校验，不应直接改动受保护文件。成员3的conformal_config.json来自独立Conf-Cal，member3_freeze.json记录主参数、阈值、代码提交及哈希，先于本流程的Test评价保存。

reference目录保留成员1参考模型，与正式模型来源不同。通过python -m scripts.member3_pipeline --stage verify核对正式配置；不需要重新训练模型或重新划分数据。
