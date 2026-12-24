# Agent Cooperation · 双人厨房协作

当前版本为 **V14**。两名智能体需要在 400 步内取料、投锅、装盘和交付。V14 在双方配合顺畅时沿用联合计划，观察到分工变化后，在六张公开地图上用 PPO 动作策略配合陌生队友。

## 从哪里开始

| 任务 | 入口 |
| --- | --- |
| 离线对比决策 | 克隆后用浏览器打开 [index.html](index.html)，选择五组对局之一，逐步查看双方行动。用 `python -E -B tools/export_replays.py` 重新生成已核验的回放数据。 |
| 调整智能体的决策 | [推理入口](src/submission.py) · [策略切换](src/switch14.py) · [特征和网络](src/chef14.py) · [双人规划](src/replan14.py) |
| 训练和导出模型 | [PPO](build/ppo14.cpp) · [训练脚本](build/train14.py) · [权重与训练轨迹](build/train) · [集成脚本](build/integrate14.py) |
| 核对实验 | [配对统计](logs/summary.json) · [压力测试](build/validation) · [跨版本对照](logs/history.json) |
| 获取提交包 | [V14 的 oj.zip](oj.zip) · [文件校验值](logs/integration.json) |
| 查找早期版本 | [V1–V4](../../../../../history) · [V5–V13](v13) · [原始开发代码](../../../../../starter) |

**协作时请留意**，直接改动 `src/` 后可运行 `python -E -B src/freeze.py` 打包，再用 `python -E -B src/verify.py` 核验。新增推理文件时，同步更新 `src/manifest.txt`。如果希望下次重建也保留改动，请修改 `build/` 中对应的开发文件与集成逻辑。重建脚本会重新生成推理文件并检查冻结版本的摘要，建议在干净的工作副本中执行。

历史版本按各自的依赖关系逐层嵌套。仓库直接保存源码和模型，无需 Git LFS。使用 `python -E -B build/deliver14.py` 可生成不含报告的训练复现包。根目录的 `oj.zip` 包含 60 个推理文件，原始 SHA-256 为 `b51ec6abe994b1322d484fb6fe4a028628187d88646b59efc7ce0c9fe00cc8d5`。

本地评测使用课程提供的模拟器。地图和环境来源见 [NOTICE](NOTICE.txt) 及 [JaxMARL 许可](THIRD_PARTY_LICENSE_JAXMARL.txt)。OpenAI Codex 参与了代码开发、实验和测试。以下均为本地结果。

## 本地结果

|搭档和指标|V13|V14|变化|差值 95% 区间|
|---|---:|---:|---:|---:|
|网络 · 综合|11.5702|11.6207|+0.0504|+0.0243 至 +0.0772|
|网络 · 公开自协作|15.0000|15.0000|+0.0000|+0.0000 至 +0.0000|
|网络 · 公开交叉|10.0285|10.1462|+0.1177|+0.0566 至 +0.1802|
|网络 · 新图自协作|12.8250|12.8250|+0.0000|+0.0000 至 +0.0000|
|网络 · 新图交叉|8.0812|8.0812|+0.0000|+0.0000 至 +0.0000|
|网络 · 迁移|10.4531|10.4531|+0.0000|+0.0000 至 +0.0000|
|混合 · 综合|12.1656|12.1931|+0.0275|+0.0061 至 +0.0503|
|混合 · 公开自协作|14.9500|14.9500|+0.0000|+0.0000 至 +0.0000|
|混合 · 公开交叉|10.8649|10.9292|+0.0642|+0.0142 至 +0.1174|
|混合 · 新图自协作|13.3813|13.3813|+0.0000|+0.0000 至 +0.0000|
|混合 · 新图交叉|9.2828|9.2828|+0.0000|+0.0000 至 +0.0000|
|混合 · 迁移|11.3320|11.3320|+0.0000|+0.0000 至 +0.0000|

两版共 7,680 局。每版每组 20 张图、120 个条件，每条件 16 局，每局 400 步。用对应 ZIP 解压后的推理文件在 JAX 环境测试。两版使用相同起点、角色和搭档随机流，五类地图等权。综合分按公开自协作 2/7、公开交叉 3/7、新图自协作 1/7、新图交叉 1/7 加权。每图重抽起点 4,000 次，同图各条件共用抽样索引。区间只反映所测地图和搭档上的起点波动，不能换算成 OJ 成绩。

- 新网络组 `fresh` 含 steel、sienna、sky。三位搭档各用 16 万条示范训练。生成训练图种子为 5167191、5167192，评估图种子为 9270131、9270132。公开图测三位，新图只测后两位。V14 在公开图交叉时合计多交 148 单，已知多房间少交 7 单。
- 混合组 `mix` 含课程策略 balanced 及先前的网络 oak、birch。评估图种子为 9270151、9270152，公开图测三位，新图只测前两位。公开交叉合计多交 64 单。两组的新图分项均没有提高。
- 在额外 40 张地图上用紧凑模拟器交叉配合，每种地形 8 张，种子 7903170 至 7903177，8 位搭档轮换，每张图各角色 6 局。480 对的交付逐局相同，共 4,298 单。记录在 `logs/hold.json`。
- 七张公开图各训练一位策略梯度队友，每图 24 个起点，双侧共 336 对。V13 的 2,411 单提高到 V14 的 2,794 单。零单由 48 局降至 17 局。按图内配对起点重抽样，场均变化为 +1.1399，95% 区间为 +0.8839 至 +1.3899。这组网络经常停工，特别是已知环路，不能据此推算官方成绩。记录在 `build/validation/summary.json`。
- 为检验对训练种子的敏感性，固定策略后再单独重训两批搭档，各七位。每图每角色 12 局，共 336 个三版本配对样本。V9-R、V13、V14 总交付为 [2271, 2451, 2658]，零单数分别为 [31, 15, 7]。V14 相对 V13 每局 +0.6161 单，相对 V9-R 每局 +1.1518 单。记录在 `build/validation/replicate.json`。三批合计 672 对，V13 和 V14 的总单数分别为 4,862 和 5,452，零单局从 63 降至 24。
- 另用完全相同的 JAX 测试条件重放暂定的历史最佳 V9-R，V14 相对 V9-R 的两组综合变化分别为 +0.1650 和 +0.1458。三版本全部测试记录保存在 `logs/history.json`、`logs/summary.json` 和对应的逐局文件里。

## 决策与训练

1. `build/integrate14.py` 从经过核对的 V13 压缩包和保存的模型权重生成 V14。`logs/integration.json` 记录六张公开图对应的模型、切换方式、输入权重摘要和逐文件摘要。搭档网络、评估种子、仿真程序和编译器均不进入推理包。
2. 在 `src/switch14.py` 中，联合计划与观测不符后，记录三种规则预测队友位置、朝向和持物的错误比例。至少观察 15 步，最小误差达到 0.212 后才考虑神经策略。模式 10、12 在普通状态将困难搭档模型的权重设为 0.35，长时间没有任务完成、持物不变或交接很少时调至 1。模式 12 还在对方长期不动时退回原策略。模式 13 平均两个模型，模式 16 只用困难搭档模型。己方持物长期不变或锅状态持续不变时退出并冷却。最后 24 步沿用原有规划。
3. `build/ppo14.cpp`、`build/cook14.h`、`build/arena14.h` 基于旧版紧凑模拟器训练 144 维输入的动作策略。模拟器简化了台面存储和放汤。潜势差奖励、GAE、两轮 PPO 截断更新和 Adam 用于训练。`build/stress14.py` 在训练中加入已有的按图训练的模仿学习与策略梯度搭档。`build/menu14.py` 测试另一种先选工作台的动作空间。四组试验含放弃的模型，合计 666,240,000 个环境步。`build/train` 保留训练轨迹、原始检查点及各进程的配置与种子。
4. `build/coop.json` 等开发试验用于选择模型，部分搭档与训练来源重叠。通用模型在新图直接接管的 256 对测试少 396 单，按工作台选择的 180 对少 182 单。详见 `build/far.json`、`build/options.json` 和 `build/extreme.json`。新图保留原交叉策略。`src/replan14.py` 为部分双锅环路与多房间图的自协作另求候选路线，重放剩余回合确实能多交付才替换。开发测试的 256 对中多交 7 单，见 `build/routes.json`。各开发方案测试条件不同，收益不可累加。
5. `logs/equivalence.json` 检查十二个初始模型的 19,200 步。`logs/chosen.json` 对最终选中的十个模型各检查 1,600 步，C++ 与 NumPy 逐次动作一致。两次检查有部分权重重叠。`logs/verify.json` 检查六张公开图、双角色、重置、批量与单局、送餐和动作摘要。`logs/pinned-fresh.json` 的 144 局从 ZIP 绑定单核重放，订单全部一致，峰值工作集 339.2 MiB，单批最长 1.468 秒，单条件累计最长 32.103 秒，告警 0 项。`logs/cold14.json` 给出 20 张生成图前 16 步的冷启动记录。

## 重建与复测

环境为 Windows、Python 3.11.15、NumPy 2.2.6、JAX 0.6.2。将仓库克隆到较短的路径，在根目录执行。重建会从历史版本和保存的权重生成根目录的 `oj.zip`，评分脚本核对已保存的逐局记录。推理本身只需 Python 标准库、NumPy 和包内文件。

```text
python -m pip install -r requirements-local.txt
python -m pip install --no-deps git+https://github.com/bold-lab-ai/JaxMARL.git@200a9bd6df9217e7b30fc1e65337ad11c9de0f51
python -E -B build/rebuild14.py
python -E -B build/prior14.py prepare stats
python -E -B build/replicate14.py stats
python -E -B build/scores14.py
python -E -B build/checkpg14.py stats
python -E -B build/hold14.py stats
```

若要实际重跑测试，在重建后执行以下命令。耗时、缓存与内存记录会因机器和并发度而变。需要重新训练评测搭档时，在另一份仓库中执行 `python -E -B build/lab14.py`，策略梯度组使用 `python -E -B build/checkpg14.py train 13 14`。训练环境改变时权重可能不同。

```text
python -E -B build/run14.py base fresh --workers 6
python -E -B build/run14.py src fresh --workers 6
python -E -B build/run14.py base mix --workers 6
python -E -B build/run14.py src mix --workers 6
python -E -B build/scores14.py
python -E -B build/checkpg14.py 13 14
python -E -B build/hold14.py base src
python -E -B build/prior14.py prepare fresh mix pg stats
python -E -B build/replicate14.py
python -E -B src/verify.py
python -E -B build/pinned14.py
python -E -B build/cost14.py
```

## 重训动作网络

重建使用已保存的权重，无需重新训练。复跑训练需另克隆一份仓库并完成重建，避免覆盖保存的检查点。原训练机使用 MinGW g++ 8.1.0，编译参数含 -march=haswell 和 -ffast-math。每条训练命令启动多个本地进程。编译器与浮点实现变化可能导致训练分歧。

```text
python -E -B build/train14.py chef 0 1 3 4 5 6 7 9 ring open bottleneck multiroom --workers 12 --cycles 1600 --every 200 --compile
python -E -B build/train14.py deep 0 1 4 5 6 7 9 ring open bottleneck multiroom --init "chef#-1600" --workers 11 --cycles 4200 --every 700
python -E -B build/stress14.py
python -E -B build/menu14.py ring multiroom bottleneck open 7 9 6 1
python -E -B build/compare14.py
python -E -B build/compare14.py --chosen
python -E -B build/integrate14.py
```
