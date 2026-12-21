# Lab 4 协作智能体 V11

正式提交只需要根目录的 `oj.zip`。共有 43 个根目录文件，9,084,795 字节。SHA-256 为 `8ba95d441f6aa816ea17c5156e933ee6701c548a15105ce315de7d7aaa55976d`。复现工程用源码和冻结权重保存，执行重建命令后会生成此包及 V10 对照包 `base/oj.zip`。

第 20 组「队队队」最近一次回传的正式成绩为 12.345，暂按上次推荐的 V9-R 登记，仍需核实实际提交编号。目标 13.038。V10 与 V11 均未收到正式成绩。不要将下面的局部提升直接加到 12.345 上。历史评分原文记录在 `logs/official.json`。

## 本地评测

| 测试与指标 | V10 | V11 | 配对差值 |
|---|---:|---:|---:|
| 独立网络综合 | 11.652 | 11.710 | +0.058 |
| 独立网络公开交叉 | 10.406 | 10.507 | +0.101 |
| 独立网络新图交叉 | 7.753 | 7.855 | +0.102 |
| 独立网络迁移 | 10.252 | 10.302 | +0.051 |
| 混合组综合 | 12.119 | 12.186 | +0.067 |
| 混合组公开交叉 | 10.937 | 11.033 | +0.096 |
| 混合组新图交叉 | 9.088 | 9.108 | +0.020 |
| 混合组迁移 | 11.091 | 11.182 | +0.091 |

两版从独立的 ZIP 解压目录加载，在同图、同角色、同起点及同随机流上比较。每组每版 20 图、120 条件、每条件 16 局、每局 400 步，共 7,680 局。按五种地形等权，公开自协作、公开交叉、迁移分别占 2/7、3/7、2/7，迁移中自协作和交叉各半。每张图内对 16 局有放回重采样 4,000 次，版本、角色和搭档共享抽样序号。两套综合差值的 95% 区间分别为 +0.0285 至 +0.0857、+0.0457 至 +0.0879。它们只能说明固定地图和搭档下的波动。差值按未取整的数据计算。

- 独立组 cedar、birch、oak 用分开的 48 万条动作示范训练，每名搭档各 16 万条。训练生成图种子 6378129、6378130，终验图种子 7703540、7703541。公开图测三名搭档，新图测后两名。三名网络在公开图分别提高 0.050、0.208、0.046 单。两名新图搭档分别提高 0.134、0.069 单。
- 混合组包含课程规则 balanced 及开发网络 drift、coop，生成图仅用前两名，地图种子 6616522、6616523。新图交叉的差值区间跨过零。生成瓶颈图少了 33 单，新环图多了 49 单。独立组零单从 2 局增到 3 局，混合组两版各 15 局。混合组的失败轨迹在冻结评测后用于诊断，后续试验均未写入提交包。
- 原始记录位于 `logs/base-*.json`、`logs/src-*.json`，分组统计在 `logs/summary.json`，每个文件的摘要在 `logs/integration.json`。两套独立加载评测都没有计时告警。源码和 ZIP 的五图双角色一致性检查见 `logs/verify.json`。单逻辑核重测 112 局，逐局订单一致，峰值工作集 270.99 MiB，单批最长 1.180 秒，单条件最长 17.473 秒。另对两套的 20 张新图逐图冷启动，记录前 13 次 16 局批量调用，新增步骤最长 1.557 秒。硬件和负载会影响耗时。

## 方法与失败尝试

V11 保留 V10 原有的强化学习选项价值、控制器和权重。本轮训练的新网络用于评测。推理改动集中在分工、队友预测和路径规划。

1. `src/dispatch11.py` 根据可观察的设施与连通性分派策略。在公开不对称厨房，靠近洋葱的一侧优先连续补料，在汤熟后给队友取盘时间。开发初筛 56 对多送 67 单，换搭档和起点复测 120 对多送 73 单。对应 `build/split.json`、`build/profile.json` 的 39 号策略。
2. `src/forecast11.py` 对五种工作阶段分别比较 16 种行为预测，按本局的失配历史选择模型，前看 45 步，最多保留 5 个候选。只在单通道瓶颈图启用这条搜索。开发试验 `build/geometrybottleneck.json` 中 144 对增加 47 单。同样搜索放到开阔、多个房间分别少送 33、73 单。开发版 route11 支持分区试验，打包时在所有目标均能到达的厨房复用等价的 service8。
3. `src/match11.py` 在公开短环图上把联合规划与预测结果的分歧纳入代价。较长公开环图和新环图的重排与收尾见 `build/ring11/NOTES.md`。手持洋葱、卡在多房间通道时，`src/loading11.py` 会试找另一个投料位置，开发细节见 `build/rooms11/README.md`。
4. `src/joint11.py` 在双人计划继续一致时尝试提前将物品放到柜台上。替换要求在原厨房重放能多交付。另取 15 张新图验证，240 对中提高 3 局，237 局持平。见 `build/joint11/README.md`。
5. `build/robust11/README.md` 记录两种额外动作扰动下的 128 对压力检查，933 单增至 959 单，角色 0 增 23、角色 1 增 3。按共享起点合并条件后区间跨零。
6. `build/diagnostic.json` 对混合组的零单局记录了本方和队友所处格、持物、锅计时与台面物品。每条记录首列为从零起的动作序号。14 局集中在同一张隔墙图，队友供料不连续。`build/signal.json` 以 200 对测试暂缓下锅的办法，三组分别损失 31、27、46 单。停滞后改换投料锅的版本在 `build/late.json` 额外 288 对只多 2 单，均未纳入 V11。

## 重建和复查

测试环境为 Windows、Python 3.11.15、NumPy 2.2.6、JAX 0.6.2。推理只需要标准库、NumPy 及包内文件。建议解压至较短的路径并在根目录执行。首先重建并从保存的逐局日志复算。

```text
python -m pip install -r v10/v9/v8/v7/v6/requirements-local.txt
python -m pip install --no-deps git+https://github.com/bold-lab-ai/JaxMARL.git@200a9bd6df9217e7b30fc1e65337ad11c9de0f51
python -E -B build/rebuild11.py
python -E -B build/scores11.py
python -E -B build/robust11/readout.py
```

若要重新评估，请在副本执行，计时与日志将重写。内存有限时可降低 workers。单核脚本使用 Windows 进程亲和性。不同硬件下的性能可能不同。

```text
python -E -B build/run11.py base mix --workers 5
python -E -B build/run11.py base fresh --workers 5
python -E -B build/run11.py src mix --workers 6
python -E -B build/run11.py src fresh --workers 6
python -E -B build/scores11.py
python -E -B src/verify.py
python -E -B build/pinned11.py
python -E -B build/cost11.py
python -E -B build/issue11.py
```

另行重训测试搭档时，先重建，再在完整评估前运行 `python -E -B build/lab11.py`。这会更新三份权重和 design.json。训练浮点差异可能改变结果。原始控制器、价值学习和搜索记录见 `v10/README.md` 与更早版本的说明。除终验和单核检查外，策略开发多使用紧凑模拟器。它的随机起点采样方式与 JAX 不同。

以下命令举例重放策略筛选，在根目录执行。其余参数见各 JSON 的 config 字段。

```text
python -E -B build/check11.py split --maps 3 --partners neural drift team direct coop shared rush --modes 0 3 10 12 15 19 21 24 27 29 30 33 35 39 --n 4 --seed 6112443 --workers 7
python -E -B build/check11.py geometrybottleneck --family bottleneck --maps 123988 123989 123990 123991 123992 123993 --partners porter direct shared neural drift team --modes 0 3 --n 2 --seed 734412 --workers 6
python -E -B build/signals11.py late --maps 5907430 5907431 5907432 5907433 5907434 5907435 5907436 5907437 5907438 5907439 5907440 5907441 --partners drift neural direct plain team shared --n 2 --modes 0 17 --workers 8 --seed 987593
```



```text
```
