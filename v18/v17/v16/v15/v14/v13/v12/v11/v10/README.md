# Lab 4 协作智能体 V10

第 20 组「队队队」本次回传的正式成绩为 12.345（区间 12.318 至 12.370），比 V5 的 12.244 高 0.101，距离助教的 13.038 还差 0.693。按上次交付的推荐包 V9-R 登记，实际提交编号及文件摘要尚待组内核实。榜单记录在 `logs/official.json`，历史子目录里的描述只对应各自实验当时的情况。

V10 尚无正式成绩。可单独上传根目录的 `oj.zip`，38 个文件，共 9,075,298 字节。SHA-256 为 `b4af13dce37b56876a0415da940ff0538038358c34cf38d1c6743f39a3e05590`。复现包只保存源码、冻结权重和记录，执行重建命令后会生成该文件及对照包 `base/oj.zip`。两者均从 ZIP 根目录加载 submission.py。

## 同一批起点上的结果

| 本地测试 | V9-R | V10 | 综合差值 | 差值 95% 区间 | 公开交叉变化 | 新图交叉变化 | 迁移变化 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 新网络 | 11.8326 | 11.8472 | +0.0146 | +0.0048 至 +0.0244 | +0.0319 | 0.0000 | +0.0031 |
| 混合 | 12.4750 | 12.5173 | +0.0423 | +0.0330 至 +0.0524 | +0.0441 | +0.0016 | +0.0695 |

两套各 20 张图、120 个条件，每条件 16 局，每局 400 步。两个版本均从独立解压的 ZIP 运行，完整评估共 7,680 局。按五种地形等权，公开自协作、公开交叉、迁移分别占 2/7、3/7、2/7。迁移内自协作和交叉各半。每张图内固定搭档，在 16 个起点上有放回抽样 4,000 次，双方版本、角色和搭档共用抽样下标。区间不能衡量更换地图与队友带来的变化。隐藏地图与正式搭档未知，不能将综合差值直接加在榜单成绩上。

- 独立网络为 rider、helper 和 steps，用另行采集的 48 万条示范训练。生成训练图种子 3100193、3100194，评测图种子 4174017、4174018。公开图测三名搭档，新图测后两名。三名搭档在公开图均有提高，新图交叉 640 对逐局持平。
- 混合组公开图用 balanced、drift 和 coop，生成图只用前两名。生成图种子 1508730、1508731。新图交叉 7 胜 6 负 627 平，主要提升来自新图自协作。评测后用混合组排查零单，后续试验未并入 V10。
- `logs/summary.json` 保存分项、角色、搭档、地图、区间和耗时。原始记录见 `logs/base-*.json` 与 `logs/src-*.json`。`logs/verify.json` 核验五张公开图的双角色动作、交付、批量一致性和重置。`logs/pinned-fresh.json` 另用一个逻辑核重放 112 局，订单逐局吻合，最大单批 0.815 秒，单条件累计最大 19.195 秒，进程工作集峰值 255.18 MiB。实际环境与负载会影响计时。

## 策略及保留的反例

1. `src/decision10.py` 根据可达原料与锅的距离分配取盘和补料。开阔图的新规则只在已知布局、搭档满足条件时使用。直接推广到六张新开阔图的开发测试少送了 63 单。
2. `src/routes10.py` 与 `src/extra10.npz` 在原路线超时且新路线可完成 13 单时才替换。公开多房间图上，新方案使能完成 13 单的初始位置和朝向组合从 9,472 增至 9,952，总共 11,232 种。离线搜索、起点枚举和复核见 `build/routes10/README.md`。
3. `src/transpose10.py` 在新连通图中尝试行列互换的路径规划，反向映射后在原始厨房重放，只接受多交付的候选。另测 20 张图、160 个起点，3 局提高、157 局持平。此项只验证共同规划。
4. `build/rooms10/` 保存多房间通道和台面策略的七轮实验。跨墙接力、厨师侧清台分别见 `build/paired10/README.md` 和 `build/paired10/CHEF.md`。均未采用。
5. `build/issue10.py` 从 JAX 实际初始状态重放混合组含零单的三个条件，核对 48 局，保留 6 局零单的四个时刻。记录 `build/diagnostic.json` 中每个时刻依次为从零起的动作序号、我方和对方位置、双方手持物、锅计时器、台面物品。手持物 3 为洋葱。紧凑模拟器的常规开发试验用另一种起点采样器，同种子不保证与 JAX 起点相同。
6. `build/clearA.json` 中 300 对测试原版 2,320 单。提前限量（模式 6、7、8）少送 512、362、516 单。延迟到持洋葱停滞后再清理（1、2、3）多送 9、8、8 单，三组零单数均未减少。`build/redir.json` 固定供料侧再测 160 对，改放盘子的位置与时机（10 至 16）最多持平，零单由 6 增至 8。模式 9 误走了未限制触发时机的分支，保留原日志但排除该列。这些结果有重叠，均不计入综合成绩。

## 复现

使用 Windows、Python 3.11.15、NumPy 2.2.6 和 JAX 0.6.2。推理只需 Python 标准库、NumPy 和压缩包内的文件。在较短路径下解压，在根目录执行以下命令，先重建推理包，再根据已存日志复算。

```text
python -m pip install -r v9/v8/v7/v6/requirements-local.txt
python -m pip install --no-deps git+https://github.com/bold-lab-ai/JaxMARL.git@200a9bd6df9217e7b30fc1e65337ad11c9de0f51
python -E -B build/rebuild10.py
python -E -B build/scores10.py
```

完整重跑会更新日志和计时，建议在副本中执行。内存不足时可下调进程数。单核测试使用 Windows 进程亲和性。

```text
python -E -B build/run10.py base fresh --workers 5
python -E -B build/run10.py src fresh --workers 6
python -E -B build/run10.py base mix --workers 3
python -E -B build/run10.py src mix --workers 5
python -E -B build/scores10.py
python -E -B src/verify.py
python -E -B build/pinned10.py
python -E -B build/issue10.py
```

隔墙图开发试验可独立执行。每次比较共用地图、角色和随机流。

```text
python -E -B build/testclear10.py clearA --maps 1508730 1508731 49510 49511 49512 49513 49514 49515 49516 49517 --partners drift direct neural team coop --modes 0 1 2 3 6 7 8 --n 3 --workers 6
python -E -B build/redirecttest10.py redir --maps 1508730 1508731 49510 49511 49512 49513 49514 49515 49516 49517 --partners drift direct neural plain --modes 0 1 2 9 10 11 12 13 14 15 16 --n 2 --workers 7
```

如需重训三名本地搭档，在重建后、完整重跑前执行 `python -E -B build/lab10.py`。此操作会重写权重和 design.json，浮点实现差异可能改变训练结果。原始训练见 `v9/README.md` 及历史子目录。额外路线重新搜索需要 C++17，使用已保存的权重重建无需编译 C++。



```text
```
