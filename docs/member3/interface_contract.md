# 成员3接口与评价约定

## 输入

核心模块只接收冻结模型给出的正类违约概率 `p=P(y=1)`。一维数组、列表或单个数均可；不接受NaN、无穷、超出0至1的值或二维概率矩阵。二分类标签只能是0和1，且数量必须和概率一致。预测允许空批次，校准和评价不允许空批次。

共形校准只读取独立 Conf-Cal；模型训练使用 Train，概率校准使用 Prob-Cal。Validation供非测试阶段检查与策略研究。Test仅用于冻结后的最终统一实验。代码无法从概率本身证明数据独立性，必须由成员1、2确认来源。

## 共形预测

`SplitConformal(alpha=0.1).fit(p_conf, y_conf, metadata=...)` 保存排序后的分数。`threshold(alpha)` 使用从1开始的 `ceil((n+1)*(1-alpha))` 顺序统计量，超出样本数则为正无穷。预测集合采用包含等号的比较。

`save(path)` 保存alpha、样本数、顺序统计量位置、阈值、排序分数和来源元数据；无穷阈值通过 `q=null` 与 `q_is_infinite=true` 表示，避免非标准JSON。`load(path)` 校验阈值和分数的一致性。保留分数用于预先指定的alpha敏感性实验，不涉及Test标签。

统一函数 `predict_set(probabilities, alpha=0.1) -> list[list[int]]` 通过 `configure_conformal()` 注入校准器。多个模型或并发实验建议分别创建类实例，避免修改全局配置。

## 金融决策

`Costs(c_fn=5, c_fp=1, c_review=0.2, review_error=0)` 使用不可变参数对象。误放行与误判高风险的成本必须为正，审核成本可以为0。

| 策略 | 正常管理 | 高风险管理 | 人工审核 |
|---|---|---|---|
| S0 | p低于0.5 | p大于等于0.5 | 无 |
| S1 | p小于等于tau | p大于tau | 无 |
| S2 | 期望成本最小时 | 期望成本最小时 | 期望成本最小时 |
| S3 | 集合为[0]且p小于等于tau | 集合为[1]且p大于tau | 其他全部情况 |

`tau=c_fp/(c_fn+c_fp)`。S1阈值相等时选择正常管理，以对齐任务书S3约定；S2成本精确相等时依次优先正常管理、高风险管理、审核，与成员1参考实现一致。S0在0.5处选择高风险。

`decide(probabilities, strategy="S3") -> DataFrame` 列为 `probability`、`prediction_set`、`decision`，行顺序与输入相同，索引重新从0开始。成员4须使用同一核心模型的概率和校准器，不能把逻辑回归的概率交给核心模型的共形校准器。

`DecisionEngine(calibrator, costs, alpha)` 提供无全局状态的同名方法。未提供校准器的类实例允许执行S0至S2，预测集合为None、共形指标为NaN；S3必须有校准器。项目统一函数会加载校准器，以便所有策略都返回共形集合。

## 人工审核错误模型

基础实验假设审核完全正确。敏感性分析假设每名审核客户以相同概率epsilon被判为真实标签的相反类别。由此审核的预测期望成本为：

`c_review + epsilon * [c_fn*p + c_fp*(1-p)]`。

评价时，审核误判的期望损失为：

`epsilon * [c_fn*审核中真实违约人数 + c_fp*审核中真实正常人数]`。

这种计算没有随机抽取误判客户，因此可复现且没有蒙特卡洛噪声。epsilon取0、0.05、0.1。S2在每个epsilon情景下更新审核期望成本再决策；S3的共形规则不因epsilon改变。若要研究固定策略承受审核质量下降的效果，需要另外定义实验，不能混用两种解释。

## 评价指标

`evaluate_policy(y_true, probabilities, strategy) -> dict` 的主要字段如下。分母为0时返回NaN，CSV写为空值，不伪装成0。

| 字段 | 定义 |
|---|---|
| total_loss | c_fn乘错误正常管理人数，加c_fp乘错误高风险人数，加审核成本及审核误判期望损失 |
| average_loss | 总损失除全部评价人数 |
| false_low_rate | 正常管理中的真实违约人数，除全部真实违约人数 |
| false_high_rate | 高风险管理中的真实正常人数，除全部真实正常人数 |
| review_rate | 审核人数除全部人数 |
| automatic_accuracy | 自动决策正确人数除全部自动决策人数，审核客户排除 |
| coverage | 真实标签落在共形集合中的人数比例 |
| average_set_size | 共形集合元素数量的平均值 |
| empty_set_rate | 空预测集合比例 |
| double_set_rate | 双类别预测集合比例 |

同时输出各类人数、正常管理率、高风险管理率及两项审核损失。这里的错误率评价的是自动决策，审核不当作拒绝；审核后的模拟误判损失单列计入总成本。三元策略的错误率不能脱离审核率单独解释。

S0至S2也报告同一核心模型的共形覆盖率和集合大小，作为模型与校准器的诊断指标；这不表示这些策略使用共形集合决策。固定alpha下四行的这两项指标应相同。

## 实验文件输入

CSV字段必须为 `sample_id,y_true,probability,model_id,split`。ID以字符串读取以保留前导0；同一文件ID唯一，Conf-Cal与评价集ID不重叠。`model_id` 建议使用包含预处理与概率校准的完整模型文件SHA256，两份文件必须一致。`split` 分别为 `conf_cal`、`validation` 或 `test`。

输出 `customer_decisions.csv` 使用每客户每策略一行，可按 `sample_id` 与成员1的人口属性合并进行公平性分析；预测集合在CSV中以JSON数组文本保存。
