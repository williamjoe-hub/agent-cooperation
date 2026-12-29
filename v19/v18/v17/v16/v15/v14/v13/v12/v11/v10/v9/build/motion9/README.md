# 复杂地图上的短时装盘接管试验

本目录用冻结的 V8-R 逐局配对，研究陌生队友长时间没有推进装盘时，由我方暂时接手的效果。所有分数均为本地 compact 模拟的送餐数。正式 OJ 的新图、对手和权重未知，不能把这里的均分当成正式成绩。

## 实验设计

推理入口在 `serve9.py`。只有当前回合的可见状态、原有动作预测误差和每局重新建立的计数器参与判断。程序以队友从拿洋葱或成品变成空手的次数估计其工作量，权重分别为 1 和 2。这个估计会把在桌面暂放物品也算入工作量。动作计算沿用原版 `robust.journeys` 和 `k.detour`，与角色相关的计数器挂在单局 Responder 上。静态地图最短路径可以缓存。

- 如果队友已有稳定工作量，或两种原有预测器中至少一种仍然准确，就维持 V8-R 的动作。
- 成品已经备好且两人手持物、锅和桌面连续 8 步无变化，或者队友至少 25 步没有更换手持物且有锅在烹饪却一直无人拿盘，触发一次短时接管。
- 比较从放下洋葱、找盘、走到锅边到送餐口的近似总耗时，短时优先走向目标。每次最长接管 6 步，接下来 10 步恢复原策略。遇到无路可绕的障碍且继续受阻，回到原动作。
- `serve9.limited` 再要求 `passage8.difficult(k)` 为真，且明确排除环形地图，因此与环形地图专用控制器互斥。实验入口若需接入 Responder，在 `corridor.guard` 之后、最后一次赋值 `self.last` 之前执行 `a = alt.last = serve9.limited(self, z, remaining, a)`。模块仅依赖原有控制器和标准库。

## 方法和数据

开发阶段有五轮。前四轮在 921000 至 921007 范围内分别试验提前装盘、延迟接管、误差门槛、限时接管。每轮只取这批地图的一部分或全部，不能跨轮累加样本。第五轮使用 921021 至 921027 的新地图，比较工作量门槛。每组按地图、搭档、初始种子、左右角色配对，每局 400 步。局面用 `arena.maps.generate` 生成，转移用 `base/dynamics.py`，两边均调用实际 `act_batch`。

| 阶段 | 模式 | 对局数 | 净送餐数 |
| --- | --- | ---: | ---: |
| 第一轮 | early / late | 120 | −59 / −29 |
| 第二轮 | delay / jam | 144 | −31 / −33 |
| 第三轮 | smart / hot | 192 | −54 / −22 |
| 第四轮 | signal / swap | 144 | −12 / +7 |
| 第五轮 | fit / fit2 | 84 | +6 / +5 |
| 第一批复核 | prod，等价于 fit | 240 | −14 |

第一批复核在 921500 至 921509 的 20 张图上测试 neural、team、plain、shared、direct、rush 六种搭档。V8-R 共送出 1,953 单，临时接管策略送出 1,939 单，18 局提高、31 局下降、191 局不变。按地图平均差计算的标准误为 0.035 单。瓶颈图净少 11 单，多房间图少 3 单。只统计复杂图也少 4 单，因此又以独立的第二批地图检验限制适用范围的策略。

第二批复核使用 921530 至 921547 的 18 张多房间图，限定到复杂图后共 144 对，送餐数从 1,157 提升到 1,167。随后在 921560 至 921571 的 12 张独立多房间图重复 96 对，送餐数从 593 提升到 598。两批均测试 neural、team、plain、direct 四种搭档。合计 240 对提高 33 局、下降 29 局、持平 178 局，零单从 7 局降为 5 局。direct 多 12 单，neural 多 4 单，team 多 5 单，plain 少 6 单。平均每局多 0.0625 单，按图计算的标准误为 0.0619 单，仍不足以确认稳定收益。建议只把 limited 当作候选，维持常规瓶颈图和环形图原策略。

## 复现

在当前目录运行。环境使用项目已有的 Python 和 NumPy。脚本从路径自身定位 `../../base` 和 `../../src`，优先读取独立包中的 `../../v8` 及其 `v7/v6`，开发目录回退至同级旧工程。复现需要原有开发搭档的脚本和权重。为避免覆盖原结果，可以替换每条命令的第一个位置参数，并把统计命令里的标签一并换掉。

```text
python -E -B dev.py first --trace --count 8 --names team neural plain shared
python -E -B group.py fast --modes late early --count 5 --names neural team plain
python -E -B group.py second --modes jam delay --count 6 --names neural team plain
python -E -B group.py third --modes smart hot --count 8 --names neural plain team
python -E -B group.py fourth --modes signal swap --count 6 --names neural team plain
python -E -B group.py fifth --first 921021 --count 7 --modes base fit fit2 --n 1 --names neural team plain
python -E -B group.py hold --first 921500 --count 10 --modes base prod --n 1 --names neural team plain shared direct rush
python -E -B group.py confirm --first 921530 --count 18 --modes base complex --n 1 --maps multiroom --names neural team plain direct
python -E -B group.py extra --first 921560 --count 12 --modes base complex --n 1 --maps multiroom --names neural team plain direct
python -E -B notes.py
```

`summary.json` 按对局、地图族及搭档汇总。`notes.py` 校验每个候选都有对应的基线结果，并计算每张地图平均分差的标准误。`stats.py` 支持单次统计，`partition.py` 进一步按地图结构统计。命令如 `python -E -B stats.py hold` 和 `python -E -B partition.py prod hold`。实验脚本、搭档、数据和记录均无须放进 OJ 包。



