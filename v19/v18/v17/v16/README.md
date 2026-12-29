# 双人厨房协作 · V16

[九组同步回放](replay.html) · [推理入口](src/submission.py) · [队友判断](src/switch16.py) · [新图动作选择](src/filter16.py) · [训练权重记录](logs/integration.json)

手动提交时只选根目录的 `oj.zip`。V16 基于 V15-R，本地结果无法确认正式 OJ 是否超过 13.038。此前回传的 12.439 没有对应的 V15-R 压缩包摘要，不能将本地增量直接加到这个分数上。

## 同场配对测试

每套各 20 张图，120 个条件，每条件 16 局，每局 400 步。两版本使用相同起点、角色和队友随机流。五类厨房等权，公开图自协作、公开图陌生协作、新图自协作与新图陌生协作的权重分别为 2/7、3/7、1/7、1/7。表中差值由未舍入的分数计算。95% 区间来自 4,000 次地图内的配对重采样，仅覆盖固定地图和固定队友下的回合波动。这两套已用来诊断初版的递交策略，追加地图与追加队友单独列出。

| 本地队友 | 指标 | V15-R | V16 | 变化 | 变化的 95% 区间 |
|---|---|---:|---:|---:|---:|
| 模仿学习 | 综合 | 11.8540 | 11.8967 | +0.0427 | +0.0225 到 +0.0625 |
| 模仿学习 | 公开图自协作 | 14.9750 | 14.9750 | +0.0000 | +0.0000 到 +0.0000 |
| 模仿学习 | 公开图陌生协作 | 10.0646 | 10.1361 | +0.0715 | +0.0285 到 +0.1139 |
| 模仿学习 | 新图迁移 | 11.4172 | 11.4594 | +0.0422 | +0.0125 到 +0.0711 |
| 模仿学习 | 新图自协作 | 13.9688 | 13.9688 | +0.0000 | +0.0000 到 +0.0000 |
| 模仿学习 | 新图陌生协作 | 8.8656 | 8.9500 | +0.0844 | +0.0250 到 +0.1422 |
| 规则与模仿学习 | 综合 | 13.0833 | 13.0860 | +0.0027 | -0.0068 到 +0.0116 |
| 规则与模仿学习 | 公开图自协作 | 14.9750 | 14.9750 | +0.0000 | +0.0000 到 +0.0000 |
| 规则与模仿学习 | 公开图陌生协作 | 11.7059 | 11.7122 | +0.0062 | -0.0160 到 +0.0271 |
| 规则与模仿学习 | 新图迁移 | 13.2578 | 13.2578 | +0.0000 | +0.0000 到 +0.0000 |
| 规则与模仿学习 | 新图自协作 | 14.6000 | 14.6000 | +0.0000 | +0.0000 到 +0.0000 |
| 规则与模仿学习 | 新图陌生协作 | 11.9156 | 11.9156 | +0.0000 | +0.0000 到 +0.0000 |

[逐项统计](logs/summary.json) · [模仿学习明细](logs/src-fresh.json) · [混合明细](logs/src-mix.json)。模仿学习组中最低的陌生协作条件为 `ring-7538102`，搭档 `azure`，我方角色 0，平均 5.6250 单。原始文件含初始种子与逐局订单。

## 陌生队友和新图专项

专项按回合等权，只比较同一行的两个版本。前 3 行是公开图上的策略梯度搭档，后 2 行是新地图搭档测试。每组都交换角色。追加队友与最后 40 张新图的 V16 结果在本版策略固定后首次评估。

| 对照组 | 配对局数 | 总交付 V15-R → V16 | 净增 | 每局差值 | 零交付局数 |
|---|---:|---:|---:|---:|---:|
| 首组队友，7 张图 | 336 | 3292 → 3394 | +102 | +0.3036 | 0 → 0 |
| 第二、三组，5 张图 | 480 | 3470 → 3629 | +159 | +0.3312 | 29 → 6 |
| 追加两组，5 张图 | 480 | 3553 → 3472 | -81 | -0.1688 | 5 → 6 |
| 首批 40 张新图 | 480 | 4445 → 4520 | +75 | +0.1562 | 1 → 1 |
| 追加 40 张新图 | 480 | 3822 → 3869 | +47 | +0.0979 | 3 → 3 |

第二、三组分开看，净变化分别为 +175、-16 单。追加两组分别为 -77、-4 单。不同队友的变化幅度差异较大。回放从首组队友中选取六局，另加一局追加组的短环堵塞，以及首批新图中订单变化最大的正反两例，便于排查行为。

[首组队友](build/validation/summary.json) · [第二、三组](build/validation/replications.json) · [追加队友](build/validation/external.json) · [首批新图](logs/hold.json) · [追加新图](logs/outside.json)

### 短环厨房的失分

短环厨房的两口锅只能从同一位置操作。在追加组第一位短环队友的第 8 局，我方扮演角色 0。队友拿着洋葱停在灶前，两锅都已煮熟，我方拿着盘子反复寻找入口。V15-R 交付了 11 单，V16 交付 0 单。可以在回放中选择“短环厨房 · 双锅堵塞”检查这一局，运行 `python -E -B build/inspect16.py 3` 可输出末段状态。

试过提前留出最后一个投料位及等待队友离开的方案。两轮 12 种设定中，一种让已测的五组短环策略梯度队友从 2,502 单增加到 2,574 单，但在另外 12 位队友的 576 局测试中从 7,107 单降至 7,029 单，故保留原候选策略。试验数据见[第二轮](build/ringsB.json)和[跨队友检查](build/ring_general.json)。

## 实现与取舍

- 只用当前回合的公开观察推断队友行为，先沿用 V15-R 的联合路线。偏离预期后，根据近期走位、面向、卡住时长、取盘与投料频率估计队友正在执行的任务。已知图的四个布局引入七组新权重，另对分区厨房调整补货时机。
- 在新图上按可达性和通道结构选择策略。开放图与单瓶颈图各有两个独立训练的模型，分别用模仿学习队友和混合队友训练。仅在两个模型选中同一替代动作，且各自比原动作高至少 2.6 个动作分值时覆盖。环形和多房间图保留 V15-R。双锅分区厨房在队友长时间没有换手且汤已备好时尝试腾出台面。
- 开发时还试了直接接管、以交互事件为决策点的训练以及隔墙递洋葱。递洋葱等改动在初版 40 图对照中净少 17 单，随后取消主动递洋葱。见[初版记录](build/ablation/logs/hold.json)与[筛选试验](build/selective.json)。筛选试验跳过了开局的联合计划，只用于比较候选方案。
- 本轮共 37 个完整训练任务，合计 1,004,160,000 个环境步，按训练日志统计，未计历史训练、试运行和评测。新增推理权重共 11 组。训练和推理动作核对共 91,200 步，分歧 0 步。详见[任务模型](logs/equivalence.json)、[公开图](logs/memorycheck.json)和[地形模型](logs/routescheck.json)。
- [提交包校验](logs/verify.json)覆盖重置、单局与批量、奖励和交付计数。两套完整测试的耗时告警共 0 条。[Windows 单核抽检](logs/pinned-fresh.json)共 176 局，最慢一批 1.571 秒，最长条件 33.01 秒，峰值工作集 378 MiB，告警 0 条。另在 [20 张新图](logs/cold16.json)分别冷启动，前 19 步最慢一批 1.618 秒。硬件、调度和搭档不同会影响实际耗时。

## 重建与复测

复现包包含 V15-R 及其历史依赖。建议将它解压到独立短路径，按 [项目环境](environment.yml)与[本地依赖](requirements-local.txt)安装依赖。本地复测使用 Python 3.11.15，课程环境文件指定 Python 3.13.5。推理只使用标准库与 NumPy。下列命令会用冻结权重重新生成同名文件，适合在新解压的副本中运行。

```powershell
python -E -B build/rebuild16.py
python -E -B build/scores16.py
python -E -B build/checkpg16.py stats
python -E -B build/repeat16.py stats
python -E -B build/other16.py stats
python -E -B build/hold16.py stats
python -E -B build/outside16.py stats
python -E -B build/replays16.py
```

若需从头评测，在重建后运行下列命令。Windows 单核脚本仅在相应平台绑定 CPU。完整测试会缓存本次运行中每张图的结果，新的解压目录不带缓存。

```powershell
python -E -B src/verify.py
python -E -B build/run16.py base fresh
python -E -B build/run16.py src fresh
python -E -B build/run16.py base mix
python -E -B build/run16.py src mix
python -E -B build/scores16.py
python -E -B build/checkpg16.py 15 16
python -E -B build/repeat16.py
python -E -B build/other16.py
python -E -B build/hold16.py base src
python -E -B build/outside16.py base src
python -E -B build/pinned16.py
python -E -B build/cost16.py
python -E -B build/replays16.py
python -E -B build/notes16.py
```

## 重跑训练

重建后可在另一份副本运行以下命令。训练使用支持 AVX2 的 CPU 和 g++。编译器与浮点实现会影响训练轨迹。原包核验请用冻结权重。重新训练后的推理包需重新评测。每个训练任务的完整命令参数、种子、训练曲线和运行秒数见 [train](build/train)。

```powershell
python -E -B build/train16.py event 1 4 5 6 7 9 --group 2 --cycles 4000 --every 1000 --compile
python -E -B build/train16.py joint 0 1 4 5 6 7 9 --group 1 --cycles 4200 --every 1050
python -E -B build/train16.py geo open ring bottleneck multiroom --group 1 --cycles 5200 --every 1300
python -E -B build/fit16.py remember 1 4 5 6 7 9 --init 'aid#-2400' --group 2 --cycles 3650 --every 912 --seed 910735 --compile
python -E -B build/fit16.py broaden 1 4 5 6 7 9 --init 'plural#-3300' --group 4 --cycles 3600 --every 900 --seed 680151
python -E -B build/fit16.py route bottleneck multiroom ring open --init 'atlas#-3900' --group 3 --cycles 4900 --every 1225 --seed 14175
python -E -B build/fit16.py crossroute bottleneck multiroom ring open --init 'atlas#-3900' --group 1 --cycles 4900 --every 1225 --seed 458892
python -E -B build/compare16.py 'event*-4000' 'geo*-5200' 'joint*-4200'
python -E -B build/aligned16.py 'remember#-3650' 'broaden#-3600' 'remember#-1824' 'broaden#-1800'
python -E -B build/checkroutes16.py 'route#-1225' 'crossroute#-1225' 'route#-2450' 'crossroute#-2450'
python -E -B build/integrate16.py
```

训练搭档池与地图来源见 [fit16.py](build/fit16.py) 和 [train16.py](build/train16.py)。本轮三位模仿学习测试搭档由 [lab16.py](build/lab16.py) 独立生成。若要重新训练策略梯度测试搭档，可在相应复测脚本后增加 `train` 参数，随后重新计算配对统计。训练与搭档生成均不使用 OJ 私有数据。环境与许可见 [NOTICE](NOTICE.txt) 和 [JaxMARL](THIRD_PARTY_LICENSE_JAXMARL.txt)。OpenAI Codex 参与实现、调试和测试。此目录不含实验报告。


OJ 包的 SHA-256 为 `b85b2b3b1f4a0efd0d2e0fa32b3b64ad97635d96e97430daaf799f3e3c78b688`。
