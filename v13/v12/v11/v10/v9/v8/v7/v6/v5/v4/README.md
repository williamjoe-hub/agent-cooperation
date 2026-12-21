# AI3002 LAB4 协作强化学习 · V4


## 如何理解分数

| 评测 | 公开图自协作 | 公开图交叉 | 新图迁移 | 综合 B |
|---|---:|---:|---:|---:|
| 用户反馈的上一次 OJ |14.746|10.466|11.569|12.004|
| TA 参考，用户提供 |15.160|11.981|12.502|13.038|
| 上版 V3，本地主开发集 |14.721|11.835|13.880|13.244|
| 本版 V4，同图同种子 |14.721|12.164|13.956|13.406|

榜单两行的 95% 区间分别为 11.975–12.033 和 13.014–13.064。上一份榜单反馈未提供提交编号或哈希，无法据此验证上传包与本地副本是否逐字节一致。主开发集有 140 个条件，采用公开的三种规则队友，分项按 2∶3∶2 汇总。它与 OJ 的 120 个条件不同。新旧两版本地配对差值 +0.163，固定地图和队友、重采样回合 1,000 次得 95% 区间 +0.146 至 +0.180。140 个条件中 43 个提高，89 个持平，8 个下降。新版线上名次尚未知。

| 补充检查 | 局数 / 版 | V3 | V4 |
|---|---:|---:|---:|
| 公开图配合初版 AB 与带 8% 噪声的分工策略 |640|10.780|11.744|
| 公开图配合冻结的本地行为克隆网络 |320|8.741|9.214|
| 50 张生成图上的自协作和 balanced 各占一半 |2,400|11.850|12.007|

最后一行取自主集与两套扩展集的共同条件。这些搭档在开发阶段使用过，复测换用评估种子，不能代表教师私有模型。学习型测试仍有一次零单，见 `build/trace/复盘.md`。主测试和两套扩展的逐局记录包括全部低分案例。新旧五套配对记录汇总见 `logs/paired.json`，这些统计存在重叠，不应把各行直接相加。

按课程的 120 个条件结构，另行检查搭档组成和地图难度。公开图选自协作、balanced、delivery 和本地行为克隆搭档，合计 70 个条件。冻结后首次取 38201、38202 作为每类的生成种子，另跑了自协作、balanced 与行为克隆网络共 50 个条件，800 局。新图迁移从 10.577 升至 10.852，零单从 16 局降为 5 局。合并后的本地综合平均从 11.828 升至 12.069。部分公开图数据来自已有评估，不能另算 1,920 局全新试验。这套搭档组合不代表官方清单，详见 `logs/blind.json`。

## 冻结文件和检验

- `oj.zip` 为 5,367,071 字节，SHA-256 为 `688fff216ef46c08dd2d34948bcaf46536a73d71a849bce7a0a57e3f591f9545`。解压后为 10 个 Python 模块和 5 个 NPZ，推理只需要 NumPy 与标准库。完整逐文件校验和见 `logs/manifest.txt`。
- `logs/verify.json` 在新进程内分别加载源文件与实际 ZIP，核对 2 图、2 角色、每条件 16 局的动作与订单，检查批处理、单局运行和重置。冷启动 6 图独立测得最长一次批调用 1.766 秒，单条件最长 19.236 秒。容器 CPU 与并发条件不同，实测不构成线上保证。

## 复核环境和路径

复现包请解压到新的空目录，以下命令都在解压根目录执行，重跑会覆盖同名输出。实测 Windows、Ryzen 9 7945HX、Python 3.11.15、NumPy 2.2.6、JAX 与 jaxlib 0.6.2、Flax 0.10.6、g++ 8.1.0，训练用 C++17。固定 JaxMARL 提交及上版训练流程另见 `reference/README.md`，其中“最终版”特指上版。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-local.txt
python -m pip install --no-deps git+https://github.com/bold-lab-ai/JaxMARL.git@200a9bd6df9217e7b30fc1e65337ad11c9de0f51
g++ --version
```

仅核对交付内容与重算分数用前三条即可，不需要 JAX 或 C++。完整的第四条从已有轨迹重建技能表和响应表，检查每个数组是否相等，生成 `build/repacked.zip`。编译器或压缩库差异可能影响不同平台的字节结果。第五条抽查 60,000 条状态与动作，包含两种角色。

```sh
python -B src/rebuild.py --quick
python -B src/results.py --suite final fresh extra
python -B src/paired.py
python -B src/rebuild.py
python -B src/audit_values.py
```

## 从环境交互重新训练

1. `reference/` 是完整 V3 复现快照。先在其中按该版本 README 的“从头训练”执行，或直接用已保存的经验在该子目录运行 `python -B src/rebuild.py`。回到本目录，将其 model、response 复制到当前的 src。初版控制器训练记录在 `reference/base/`，根目录的 `base/src` 仅用作压力测试搭档。
2. 两次响应采样都从 V3 技能入口出发。C++ 探索与无噪声补边仅用于离线训练，随后在折扣 0.982 下做 260 层价值迭代。价值表训练数据与门控试验均来自公开布局，未使用隐藏编号、隐藏种子或教师私有参数。
3. `retime.py` 默认复用随附的 79 条正回报轨迹，如需从头进行搜索，添加 `--collect`。它会针对同一公开多房间图重新尝试 120 条路线，所需时间较长。训练记录中有两批响应采样和一次合并更新，不能当成多个独立训练种子。

```sh
python -c "from pathlib import Path;import shutil;[shutil.copyfile(Path('reference/src')/n,Path('src')/n) for n in ['model.npz','response.npz']]"
python -B src/dyna.py --n 160 --width 540 --depth 116 --workers 9
python -B src/dyna.py --n 88 --groups 1 --width 2100 --depth 145 --workers 10
python -B src/make_values.py --name values --workers 8
python -B src/retime.py --input reference/src/skills.npz --logs reference/logs --output src/skills.npz --audit
python -B src/sweep.py --tune --n 24 --workers 3 --styles balanced --modes 0 2 --seed 170033 --name select
python -B src/gate.py
python -B src/freeze.py
```

`logs/wide.json` 保存原始两批合并生成的计时、图规模和配置，当时将 wide.npz 原样复制为 values.npz。上面的命令直接写出最终同名文件。`--tune` 在拟合门控之前开放所有地图的动作表，模式 0 用滚动规划，模式 2 启用动作表和短路径重接。两种方案各测 240 局。每图的配对均值差大于 0.10 单才采用动作表。重新采集后 480 局订单全部与最初记录相同。

## 用固定环境重新评测

按以下顺序运行，每次仅需执行一条。按可用内存调低并行度。重跑主集时可加 `--no-cache` 忽略本机生成的中间分片。正式交付不含缓存。模拟器用随附的课程适配代码，批大小 16、回合长度 400。独立环境的首次编译耗时不计入策略推理。

```sh
python -B src/verify.py
python -B src/benchmark.py --suite final --workers 8
python -B src/benchmark.py --suite fresh --workers 5
python -B src/benchmark.py --suite extra --workers 8
python -B src/results.py --suite final fresh extra
python -B src/strangers.py --engine jax --workers 4
python -B src/heldout.py --version v3 --workers 5
python -B src/heldout.py --version current --workers 5
python -B src/paired.py
python -B src/cold.py --workers 2
python -B src/build_replay.py
python -B src/blind.py --workers 10
```

`logs/neural_partner.npz` 是辅助测试模型，不在推理包内。如需重训此搭档，用 `python -B src/neural_partner.py --n 16 --epochs 14 --test-n 16 --workers 3`，然后重新运行两版 heldout 和 blind。V3 与 V4 要用相同的测试搭档和评估器。

## 交接图失败复盘

用 `python -B build/trace/replay_zero.py` 重放原批次，再运行 `python -B build/trace/test_guard.py`。试验在局部进程中调整响应函数，使用本地转移模型比较门控条件，未修改推理包。原始交接图的 16 个供料场景中，提前递盘能把零单局救到 7 单。但在 72 个独立起点上，要求双方空手、已有熟汤、交接台洋葱足够且取盘不比取洋葱远的版本 1 胜 68 平 3 负，均分从 5.875 降到 5.833。宽松的规则提升到 6.042，但原有 31 个高分回合中有 5 个下降，零单数仍为 7。两项变体均未启用。
