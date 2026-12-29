# 可预测搭档的回退实验

使用冻结的 V9 首版作基准。两张图分别为 counter_circuit 和公开的生成环图，所有候选都用同一规则判别，未见图仍走原有分支。伙伴来源是 lab9.peer，环境和伙伴种子与首次诊断不同。所有实验只用开发集。每个起点均测试两个角色，奇数位置互换出生格。

- probe 对比禁用联合策略、单步提高误差阈值、固定观察后选择，以及独立模型阈值。
- gate 对比两类预测器的误差差异、手持物变化次数、队友姿态变化次数以及初期决策。
- target 组合动作与手持物观察，筛选对其他队友改动较少的条件。
- cross 只复查选中的模式。模式 20 与模式 12 使用同一规则，在新的 10 种伙伴与起点组合上重新运行。

从项目根目录可用下列命令复现。若 V9 首版代码已放在独立目录，先将 plus.py 中的 src 路径指向首版解压的代码。每批用了五个进程，跨模式重复的纯函数有缓存，所以耗时不能代表独立冷启动。

    python -E -B build/pairplus/plus.py probe --ids 4 6 --users cargo coop drift direct shared --n 4 --seed 144291221 --modes 0 1 2 3 4
    python -E -B build/pairplus/plus.py gate --ids 4 6 --users cargo coop drift neural team --n 6 --seed 164291563 --modes 0 5 6 7 8
    python -E -B build/pairplus/plus.py target --ids 4 6 --users cargo coop drift shared direct --n 4 --seed 163292334 --modes 0 9 10 11 12
    python -E -B build/pairplus/plus.py cross --ids 4 6 --users cargo coop drift neural team direct shared early plain flex --n 7 --seed 172707313 --modes 0 20
    python -E -B build/pairplus/report.py probe gate target cross

## 复查结果

另用五个伙伴和一批新种子重复验证，期间没有改动规则。两次复查的伙伴构成不同，合并结果中重复参与的伙伴权重更大。

    python -E -B build/pairplus/plus.py confirm --ids 4 6 --users cargo coop drift team direct --n 7 --seed 175853086 --modes 0 20
    python -E -B build/pairplus/summary.py

最终候选见 protect9.py。观察至少 30 次后，若队友姿态变化次数低于观察次数的 70%，且三个独立预测模型中的最低错误率不足 17% 并低于另一组预测器的最低错误率，则本局余下阶段保留独立规划。这里的姿态包括位置和朝向。这个回退条件只依赖本局观察，不读取伙伴名、地图编号或种子。

| 复查 | 配对数 | 原版订单 | 候选订单 | 每局差值 |
|---|---:|---:|---:|---:|
| cross | 280 | 2620 | 2627 | +0.025 |
| confirm | 140 | 1305 | 1309 | +0.029 |
| 合计 | 420 | 3925 | 3936 | +0.026 |

同图、同伙伴、同起点的两种角色合为一组重采样，每局差值的探索性区间约为 −0.045 至 +0.105。cargo 净增 22 单、team 增 7 单，direct 减 11 单、drift 减 4 单。两张图分别净增 27 和净减 16。该规则能修复一部分易预测伙伴上的退步，但广泛改善的证据不足，不能从这些数据推断 OJ 提升。

针对 direct 的回退，又尝试延迟生效、要求更高的物品交互频率，或要求更大的误差优势。100 对开发新起点的三个候选分别为 −2、0、0 单，未据此变更推荐。

    python -E -B build/pairplus/plus.py narrow --ids 4 6 --users cargo direct drift coop neural --n 5 --seed 176441516 --modes 0 13 14 15
