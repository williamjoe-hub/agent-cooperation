# 公开多房间图的洋葱中转

仅 `cache9.py` 用于推理。接入时在 `responder.py` 导入 `cache9`，在 `serve9.limited` 的调用之后、最后一次 `self.last = a` 之前执行 `a = alt.last = cache9.choose(self, z, remaining, a, True)`。最后的参数开启较保守的触发门槛。模块先检查这张图是否属于已有地图，再按宽度、全体地板格和所有固定设施逐项匹配。十张公开图里只匹配从零开始编号的 9 号 known-multiroom。策略不读取地图编号或搭档身份。

## 策略

这张图的洋葱位于左上角，离中间的锅隔着一道墙。直接送一颗洋葱需要绕到最底下一排。新策略按顺序使用台面 30、39、21、12，先在左侧放最多两颗洋葱，再带上一颗经底部通道进入中间。队友可以先取用，库存尚在时也可以由自己从另一面取用。台面编号按从左到右、从上到下、由零开始计算。

控制器只在当前回合已积累足够多的搭档动作样本且原有三种预测器都经常出错时介入。最后 31 步、已有明确装盘任务、遇到持续阻挡等情况保留原动作。判断是否已有人从中间房间取过洋葱只使用本局相邻的两次观察。静态图形判定可缓存。

## 配对实验

每局 400 步，使用项目自带的 compact 转移函数和两边实际的 `act_batch`。V9 基线为调整本模块之前的代码，`frozen` 下保留当时的入口和反应式控制器，其他依赖仍从 `../../src` 读取。两边在每份地图和种子上使用相同初始摆放和相同角色。全部是本地结果。

- 开发阶段在 6 种学习型搭档上比较 5 种策略。只强制投放的三个策略，48 对分别变化 +3、−10、−26 单。投放后自行回收，最多一颗和最多两颗两个方案分别提高 29 和 35 单。
- 第一批复核使用 10 种学习型搭档，共 60 对。普通方案从 416 单提升到 435 单，但三种贪心策略的 18 对从 183 单降至 176 单。保守方案从 416 单提升至 426 单，贪心搭档保持 183 单。
- 第二批换独立初始种子，直接调用独立模块。保守方案在学习型搭档 40 对从 268 单提升至 283 单，三种贪心搭档 12 对保持 118 单。另测了放宽门槛的实验分支，只跑过这一批。
- 两批保守方案在学习型搭档合计 100 对，684 单提高到 709 单，贪心搭档合计 30 对均为 301 单。单张地图上的效果不能推算成全套正式 OJ 分数。

## 复现

在本目录执行命令。脚本优先读取 `../../v8` 及其 `v7/v6` 下的搭档，开发环境也支持同级的旧工程。依赖 Python 和 NumPy。相同命令会重新写入同名原始记录。所有实验脚本、搭档、数据与日志均不进入 OJ 包。

```text
python -E -B play.py base --first 925000 --count 2 --maps 9 7 --n 2 --trace --names neural team direct plain rush shared
python -E -B play.py run1 --first 925000 --count 2 --maps 9 --n 2 --modes push light quota --names neural team direct plain rush shared
python -E -B play.py run2 --first 925000 --count 2 --maps 9 --n 2 --modes one central --names neural team direct plain rush shared
python -E -B batched.py hold --first 926000 --count 1 --maps 9 --n 3 --modes base central guard --names neural direct team plain shared balanced patient rush delivery early flex hold quick
python -E -B batched.py verify --first 926122 --count 1 --maps 9 --n 2 --modes base safe timid --names neural direct team plain shared balanced patient rush delivery early flex hold quick
python -E -B batched.py exact --first 926000 --count 1 --maps 9 --n 3 --modes safe --names neural direct team plain shared balanced patient rush delivery early flex hold quick
python -E -B audit.py
```

`audit.py` 生成 `summary.json`。其中 `central` 和 `guard` 表示开发代码中的普通版与保守版，`safe` 表示直接运行独立模块的保守版。`exact` 用独立模块在第一批复核的相同初始条件上核对结果，不增加样本量。
