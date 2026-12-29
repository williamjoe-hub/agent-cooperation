# V11 多房间试验

接入仅需 loading11.py。将该文件复制到提交目录，在 responder.py 导入 loading11，并在 Responder.policy(self,z,remaining) 入口、观察和动作统计之前执行

```python
via = loading11.propose(self, z, remaining)
if via is not None:
    return via
```

限制范围为有两个锅、连通且沿同一轴出现至少两处单格窄口的地图，排除环形与独立供料配置。只有携带洋葱且出现明显停顿，才把同伴当前格视作障碍，找不同方向可达的投料面，允许为已有进度的锅多走几步。最多保留六步，一旦朝向、位置、目标、手持或前方占位不符就重评。历史只保留在本局 Responder 实例。其余状态沿用基线。

## 结果

基于 V10 解压版本，单局 400 步，角色对换、相同起点与伙伴随机种子。以下统计为本地 compact 每局出餐数。公开地图含开发筛选，不能当成正式分数。

|集合|配对局数|原版|候选|每局差|95%重采样区间|
|---|---:|---:|---:|---:|---|
|公开多房间|136|908|938|+0.221|[0.052, 0.412]|
|八张新图|64|436|437|+0.016|[-0.125, 0.141]|
|去掉 escape 筛选批次后，公开和新图合并|168|1138|1154|+0.095|[-0.024, 0.232]|

按批次、地图、伙伴及起点组合聚类，将两个角色一起有放回抽样 10000 次，区间不含模型筛选及隐藏伙伴分布差异。bays 生成图偏向绕行距离较大的布局，final 则取连续四个新种子。最后的 final 批次 40 对 329→326，其中 coop 净损 3 单，说明在新图上仍可能引入退步。正式单文件模式 23 在这 40 对中与模式 17 的逐局分数和覆盖次数完全一致。

solo 三种单人路线在常有伙伴抢道时显著失分，stage 提前囤料同样失分。burst 只在队友位于接收侧时启用，最好模式 15 在 32 对中仅多 1 单。escape 的模式 19 干预所有手持，开发多 17 单，但 range 复测 48 对少 10 单，已淘汰。最终保留模式 17，仅干预投料。wide、bays、final 为后续验证。没有达到每局多 1 单的目标。

## 复现

在 lab4-v11 下运行，使用包含 NumPy 的 Python。需要 base 与 src，以及内嵌 v10 或相邻的 lab4-v10。run.py 默认四进程，重新运行相同标签会重写对应 JSON 和 JSONL。现成记录可直接使用最后两行命令核查。

```
python -E -B build/rooms11/run.py solo --boards 0 --users cargo coop drift neural shared direct team delivery --n 3 --modes 0 1 2 3
python -E -B build/rooms11/run.py stage --boards 0 --users neural coop drift cargo direct shared team delivery --n 3 --modes 0 4 5 6 7 8 9
python -E -B build/rooms11/run.py burst --boards 0 --users neural coop drift cargo direct shared team delivery --n 2 --modes 0 10 11 12 13 14 15 --seed 148640311
python -E -B build/rooms11/run.py escape --boards 0 --users neural drift cargo coop direct shared team delivery --n 2 --modes 0 15 16 17 18 19 --seed 154613801
python -E -B build/rooms11/run.py range --boards 0 1113009 1113019 1113025 1113041 1113043 --users steps rider helper balanced --n 1 --modes 0 19 --seed 147699811
python -E -B build/rooms11/run.py wide --boards 0 --users steps rider helper neural cargo coop drift direct shared team delivery --n 4 --modes 0 17 20 --seed 185869711
python -E -B build/rooms11/run.py bays --boards 0 1114008 1114012 1114049 1114050 --users spark weave porter patient --n 1 --modes 0 17 21 --seed 178931343
python -E -B build/rooms11/run.py final --boards 0 1115000 1115001 1115002 1115003 --users steps drift coop delivery --n 1 --modes 0 23 17 --seed 188012445
python -E -B build/rooms11/report.py solo stage burst escape range wide bays final
python -E -B build/rooms11/summary.py
```
