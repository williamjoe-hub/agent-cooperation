# AI3002 LAB4 · 协作强化学习 V5


双击 `compare.html` 可以逐步对比同一局交接图的 V4 和 V5。第 87 步两边的锅都已开始工作，最终订单分别为 0 和 7。`replay.html` 另存 V5 开发集最弱条件，以及同起点自协作的轨迹。两个页面均可离线打开。

## 评估口径

| 来源 | 已知图自协作 | 已知图交叉 | 新图迁移 | 综合 B |
|---|---:|---:|---:|---:|
| 此前收到的 OJ 反馈 |14.746|10.466|11.569|12.004|
| 助教参考成绩 |15.160|11.981|12.502|13.038|
| 本地主开发集 V4 |14.721|12.164|13.956|13.406|
| 本地主开发集 V5 |14.783|12.362|14.035|13.532|
| 本地混合搭档 V4 |14.721|11.113|10.852|12.069|
| 本地混合搭档 V5 |14.783|11.267|10.945|12.180|

前两行来自已有榜单反馈，未提供上一次 OJ 提交编号或文件摘要。对应区间分别为 11.975–12.033 和 13.014–13.064。只能在相同的测试集内做版本比较。综合分按 2∶3∶2 汇总，每类图等权，先在类内平均每张图，再取五类的平均。正式评测的地图与学习型搭档未知，无法从本地结果推断排名。

- 主开发集使用 balanced、delivery、patient。140 个条件，每条件 16 局，每局 400 步。V5 共 29,789 单，零单 0 局。32 个条件均分提高，108 个持平。V5 的 95% 区间为 13.501–13.563。与 V4 配对增量 +0.125，区间 +0.100–+0.149。主集区间以 `logs/results-final.json` 为准。每图内配对重采样回合 1,000 次，固定地图与搭档。`v5stats.py` 再按另一顺序抽样，区间末位有微小差异。
- 混合测试按 120 个条件组织，公开图使用自协作、balanced、delivery 和本地行为克隆网络。生成种子 38201、38202 的 10 张图使用自协作、balanced 和同一网络。1,920 局中 178 局提高，52 局下降，1,690 局持平。零单从 6 局降到 4 局。综合增量 +0.110，配对区间 +0.081–+0.140。部分公开图成绩与开发集共用。
- 另取种子 44001、44002 的 10 张新图核验迁移。每版 800 局，迁移从 11.070 到 11.123，配对增量 +0.053，区间 +0.031–+0.076。23 胜、5 负、772 平，退步都在 handoff-44002。两版各有 26 局零单，发生在网络搭档测试中的交接和多房间图。V5 的自协作均值 13.606，规则搭档 11.088，网络搭档 6.191。网络只用于本地测试。
- 在主集与两个扩展集的 50 张生成图上，仅取自协作和 balanced 各占一半，迁移从 12.007 提高到 12.050。提升主要来自自协作。其中 1,600 局的 balanced 交叉均值只提高 0.000625。
- `logs/v5-comparison.json` 汇总主集、扩展、陌生队友和第一组混合新图，共 6,560 对去重回合。加上 `logs/independent.json` 的 800 对独立回合，共 7,360 对。`logs/breakdown5.json` 按角色、地图和搭档拆分差值。各汇总表中的局数有重叠。

## 这版改动

1. 针对交接图的供料方，估计柜台与搭档手中的库存。常规预测持续失准才切换分工。减少多余洋葱并在长时间无人取货时重排物品。实现见 `src/hatch.py` 和 `src/responder.py`。
2. 在 V4 的 2,480 条轨迹上追加 1,608 条 delivery、patient 轨迹，累计新增 643,200 个联合步。三组动作价值方案分别试验 420 局。只在改进超过 0.10 单时替换，四张图采用折扣率 0.994 的长期方案。选型依据为 `logs/vs4.json`、`longqtest.json`、`chanceqtest.json`，阈值见 `src/select5.py`。
3. 重新安排联合路径。已知多房间图第 13 单最早时刻从 393 到 391，可接入的合法起点从 7,360 到 9,472。新图在符合条件的布局上额外展开至多 8,800 个节点，完整重放并择优，见 `src/exact.py`。单独抽出规划器的 432 局紧凑模拟测试在 `build/qctest/`，与完整 JAX 评估分开统计。

## 环境与复核

复现包请解压到新的空目录，Windows 建议使用较短的英文路径。以下均在解压根目录执行。推理只依赖 NumPy 和 Python 标准库。复现实测环境为 Ryzen 9 7945HX、Windows、Python 3.11.15、NumPy 2.2.6、JAX 与 jaxlib 0.6.2、Flax 0.10.6，C++ 训练程序使用 MinGW g++ 8.1.0，需支持 C++17。`environment.yml` 和 `requirements-simulator.txt` 是随课程开发包保留的环境说明。重现本文的本地配对实验请使用下面的配置。完整重测会比对归档环境版本。

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-local.txt
python -m pip install --no-deps git+https://github.com/bold-lab-ai/JaxMARL.git@200a9bd6df9217e7b30fc1e65337ad11c9de0f51
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
~~~

**先复核原有材料。** 复现包内不重复嵌入 OJ 压缩文件。第一条命令从 `src/manifest.txt` 重建根目录的 `oj.zip`，与 `logs/manifest.txt` 核对。以下操作无需重新收集轨迹。

~~~powershell
python -B src/freeze.py
python -B src/rebuild5.py --quick
python -B src/v5stats.py
python -B src/breakdown5.py
python -B src/latency5.py
python -B src/compare5.py
python -B src/rebuild5.py
~~~

快速检查逐文件摘要。最后一条需要 g++，用随包轨迹重建路径库和三种动作价值候选，核对参数，并从第 259 层抽查 60,000 个状态的下一次价值更新及 2,000 个无噪声规则动作。成功时输出 `Archive byte match True`，另存 `build/repacked.zip`，保持 `src/` 不变。`src/verify.py` 另用独立进程分别加载源目录和 ZIP，检查双角色的动作、交付、批量一致性与重置。`logs/latency5.json` 汇总本机调用耗时，未涵盖官方容器的全部运行成本。训练、模拟器和其他队友的耗时不计入策略调用。

## 单核复测与额外试验

在 Windows 上使用 `python -B build/singlecpu/check.py`，先确保根目录已有 `oj.zip`。单独的推理子进程使用一个逻辑核，复查 bottleneck-13512 的自协作和 multiroom-44002 中本方角色 1 与 balanced 配合。32 局交付数逐局一致。两条件中冷载最长 0.440 秒、单批最长 1.255 秒、单条件最长 56.967 秒，工作集峰值 165.50 MiB。实际评测硬件、调度与整场时长不同。

`build/supplytest/README.md` 记录了更快搬动交接物品的补充实验。直接把等待时间缩短至 13 步，两次试验的均值增减方向相反，且两批各多了 3 局零单。仅完成首单后再缩至 10 步的变体也保留了逐局结果。实验在进程内替换供料决策，提交包保持冻结版本。

## 从上版继续训练

以下为可选的完整重跑，会替换同名产物，建议另解压一份。`v4/` 是上一版的完整复现材料。初版的选项学习、响应模型、联合经验、行为克隆搭档和 V4 探索详见 `v4/README.md` 与 `v4/reference/README.md`。V5 沿用 V4 的 `model.npz`、`response.npz`、`logs/roll-*.json.gz` 与行为克隆权重。根目录中的 `reference/` 是 V3 的冻结依赖，`base/src/` 提供初版搭档，勿改写。保留 `v4/` 原始日志用于配对。

~~~powershell
python -B src/dyna.py --maps 4 5 7 8 9 3 --groups 2 --style 1 --n 140 --width 1200 --depth 164 --workers 6 --name extraq
python -B src/dyna.py --maps 4 5 7 8 9 3 --groups 3 --style 2 --n 128 --width 950 --depth 130 --workers 6 --name extraq
python -B src/make_values.py --logs roll extraq --name longq --audit --discount 0.994 --workers 7
python -B src/chance.py --logs roll extraq --name chanceq --audit --discount 0.986 --workers 6
python -B src/sweep.py --n 20 --seed 40501 --maps 4 5 7 8 9 3 6 --modes 2 --workers 7 --styles balanced delivery patient --name vs4
python -B src/sweep.py --n 20 --seed 40501 --maps 4 5 7 8 9 3 6 --modes 2 --workers 7 --styles balanced delivery patient --values ../build/longq.npz --name longqtest
python -B src/sweep.py --n 20 --seed 40501 --maps 4 5 7 8 9 3 6 --modes 2 --workers 7 --styles balanced delivery patient --values ../build/chanceq.npz --name chanceqtest
python -B src/select5.py
python -B src/reschedule.py --count 50 --width 120 --workers 3 --compile
python -B src/improve.py --iter 24 --size 185 --width 55
python -B src/improved_library.py --maps 9 7 --audit
Copy-Item -LiteralPath build/candidate.npz -Destination src/skills.npz
python -B src/freeze.py
python -B src/rebuild5.py --quick
~~~


全量重测会替换归档日志。可以降低 `--workers` 控制并发和内存。计时会随硬件、并发和缓存变化。`heldout-current.json` 中若有 `delta_vs_v3`，对应的是历史 V3。V5 与 V4 的配对表由 `v5stats.py` 汇总。`paired.py` 是其导入的兼容模块。重跑网络队友后，用 `replay5.py` 重新核验并提取轨迹，随后运行 `compare5.py`。

~~~powershell
python -B src/verify.py
python -B src/benchmark.py --suite final --workers 6
python -B src/benchmark.py --suite fresh --workers 5
python -B src/benchmark.py --suite extra --workers 7
python -B src/results.py --suite final fresh extra
python -B src/heldout.py --version current --workers 5
python -B src/strangers.py --engine jax --workers 4
python -B src/blind.py --workers 5
python -B src/independent.py --workers 10
python -B src/cold.py --workers 2
python -B src/v5stats.py
python -B src/breakdown5.py
python -B src/latency5.py
python -B src/replay5.py
python -B src/compare5.py
python -B src/build_replay.py
~~~


~~~powershell
python -B build/charts5.py
python -B build/comparefig.py
~~~

## 组队和 AI 说明
