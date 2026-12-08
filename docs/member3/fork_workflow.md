# 成员3的Fork与Pull Request协作

本地Git工作区为 `TrustCredit-collab`，分支为 `feature/decision`。原先的 `TrustCredit` 文件夹保留为独立开发备份；后续Git协作在本工作区继续。

## 远程关系

| 名称 | 地址 | 用途 |
|---|---|---|
| origin | https://github.com/AQisHappy/TrustCredit | 个人Fork，推送成员3分支 |
| upstream | https://github.com/hoooly-z/TrustCredit | 小组主仓库，接收其他成员已合并的修改 |

Pull Request方向为 `AQisHappy:feature/decision` → `hoooly-z:main`。当前提交使用草稿PR，供组员提前检查接口；正式模型实验可在同一分支继续补充，推送后PR会更新。主仓库维护者负责审阅和合并。

## 获取主仓库的新进展

在仓库根目录执行，先确认 `git status` 中没有未处理的本地修改：

```powershell
git status
git switch feature/decision
git fetch upstream
git merge upstream/main
```

遇到冲突时根据模块归属协调并保留双方需要的内容。不要通过覆盖数据文件解决冲突，也不要重新划分数据。

## 继续提交成员3修改

```powershell
.\.venv\Scripts\python.exe -m pytest -q
git diff
git add src/uncertainty.py src/decision.py config/member3_experiment.json
# 按本次实际修改补充scripts、tests和文档的具体路径。
git commit -m "Update member 3 decision module"
git push origin feature/decision
```

成员2交付后，先确认其正式概率接口与冻结模型，再运行Validation联调。正式Test应按全组冻结安排统一执行；成员1提供的参考结果与本模块的参考Validation结果不能标为正式团队结果。
