# V9 环形厨房的双人任务规划

部署只需要 ring9.py 和 V8-R 原有模块。在 responder.py 中导入 ring9，并在 Responder.policy(self, z, remaining) 函数开头、读取新观察前加入下面三行。

    via = ring9.recommend(self, z, remaining)
    if via is not None:
        return via

recommend 已检查 a.unseen，新图直接沿用既有决策。自配合的成对轨迹一旦失配，原框架才会调用 Responder。新模块不改变自配合入口。

## 每步逻辑

- 筛选 12 至 16 个连通地格、每格有两个移动方向的环图。小环和长环保留 V8-R。前 12 步让原有策略估计队友。若三个既有贪心模型中有一个近期预测误差低于 16%，保留原有策略。
- 用当前局队友实际的朝向、位置和手持物，更新 6 种取盘时机和装锅选择的预测误差。选取误差最小者评估接下来每个联合任务需要队友多大幅度改变行为。碰撞导致动作不同但结果相同的情况不计入误差。
- 对两名厨师都枚举可达任务，原有 team._choices 排除换位、抢同一物品等冲突。每层保留五个组合，最多 20 层，时间窗 24 至 55 步。联合方案按订单数、已耗时间、已有加工进度和队友偏差代价排序。前十步的偏差权重从 1.85 降至 0.45，以降低对近处让路和远期转向的过度依赖。
- 只执行首个交互中的己方动作，最多 7 步。己方姿态、手持物或锅台状态不一致，或即将进入队友占用位置时重新分工。长时间无进展时交回原策略。
- 预测误差和动作队列保存在每局独立的 Responder 中。缓存仅用于纯函数，其键包括地图和局面。推理不读取伙伴名称、评测种子、文件或其他对局观测。

## 本地实验

在 lab4-v9 目录下执行。独立包把下列命令中的 ../tmp/l4env/Scripts/python.exe 换为安装了 NumPy 的 Python。脚本优先寻找随包的 v8/build、v8/v7/v6，再尝试同级目录 lab4-v8。bench.py 固定 base、使用本地伙伴和 compact 转移。每组分别扮演两个角色，半数局互换起点，每局 400 步。不同版本共用起点和伙伴随机种子。日志会写到 build/pair9 内。

    ../tmp/l4env/Scripts/python.exe -E -B build/pair9/bench.py calibrate --ids 4 6 --n 6 --users direct shared neural team flex plain early --modes 0 10 22 --seed 156108412
    ../tmp/l4env/Scripts/python.exe -E -B build/pair9/bench.py review --ids 4 6 925500 925502 925505 925508 925514 925515 --users direct team neural shared flex --n 2 --modes 0 90 --seed 151907011
    ../tmp/l4env/Scripts/python.exe -E -B build/pair9/bench.py gate --ids 4 6 925500 --users neural --n 1 --modes 0 90 91 --seed 151907011
    ../tmp/l4env/Scripts/python.exe -E -B build/pair9/estimate.py

0 是冻结基准，10 是短期加权实验，22 采用更高的触发阈值。90 调用 ring9._propose，91 调用最终入口 ring9.recommend。最终模块跳过中途未观测到的动作，另加图结构检查。review 的 6 张图按种子从 925500 开始取前 6 张 7×7 生成环图，验证范围限于能触发该策略的地图。估计区间将同一图和伙伴下的局次作为一组重采样。样本有限且伙伴来自本地开发池，不能换算成正式 OJ 分数。

## 选择依据

| 测试 | 配对局数 | V8-R | 方案 | 每局变化 |
|---|---:|---:|---:|---:|
| 公开两图调参，模式 10 | 168 | 9.006 | 9.292 | +0.286 |
| 公开两图调参，模式 22 | 168 | 9.006 | 9.161 | +0.155 |
| 公开两图复核，模式 90 | 40 | 8.950 | 9.425 | +0.475 |
| 六张新图复核，模式 90 | 120 | 9.825 | 9.550 | −0.275 |

公开复核中 neural 和 shared 分别净增 12 单和 8 单，team、flex 分别减少 2 单和 1 单。新图复核的 33 单损失中，23 单来自 neural。公开图的分组重采样区间为 −0.050 至 +1.050，新图为 −0.592 至 +0.033，两者都跨过零，因此保留旧版对未见图的处理。最终入口在测试用的已知中环上等价于模式 90，在未见图等价于模式 0。gate 是三张图的分支一致性检查，不能视为新的效果样本。再次运行 estimate.py 可从 calibrate 和 review 的 JSONL 重建 estimates.json。
