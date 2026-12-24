# 在公开图上减少动作价值的截断误差

本实验复用 V6 的 52 份轨迹（5,688 局），不增加离线采集。选择过程使用紧凑模拟器的独立起点，三种规则搭档与本地学习搭档都只在评测驱动中加载。每个条件让两种方案使用相同起点、角色、搭档随机种子。每局 400 步，角色逐局交替，初始位置每两局交换。搭档 rush、team、neural 参与本轮选型，未使用 hold。

## 两轮候选

1. 对公开轨迹中出现的每个状态，加入一步可到达、且再走一步可回到本轮已有状态集合的中间状态。做两轮扩展，按两种角色分别考虑同一时间步上的交互先后。模型取 balanced 的无噪声预测。设 B 为取最大动作价值的 Bellman 更新，折扣 0.993，初值零。每轮以旧值的 23% 加 B 给出新值的 77% 作为下一层，训练 480 层。最后按更新一次的动作价值取最大动作，实施时不引入额外等待。这样可以减轻固定截断步数造成的末单偏差。候选名为 smooth。
2. 第二个候选 safe 在第一轮结束后，逐状态估算搭档动作偏差造成的价值变化。对五个移动与等待动作分别重算后继，比较即时交付加折扣后继价值与原先预测。每项差值截断到 −0.32 至 +0.12，未进入训练图的后继按 −0.085 估算。取五项均值乘以预测出现偏差的权重，正常为 0.049，未找到目标为 0.175，被挡时为 0.22。将此项加到每条边的即时回报，保持校正固定再迭代 176 层。此处是局部风险近似，评估中只统计真实有效交付。

## 选型与重建

第一轮十图分别搭配 balanced、delivery、patient 和 rush，每格 10 对，共 400 对。第二轮限定 V6 原先已启用主表的八张图，每格 8 对，共 256 对。每张图选择相对 V6 四项均值提高超过 0.10 单、任一搭档退步不超过 0.125、rush 未下降的最高增益候选。两轮起点不同，两种候选分别对照当轮的 V6。入选的 5 张图增加 team、neural 再用全新起点各测 16 对，共 480 对。最终要求前三个规则加 rush 的均值、六搭档均值都提高，且任一搭档退步不超过 0.25。筛选依据为本地实验，未将被筛选的结果作为独立测试分数。

在 V7 复现包根目录执行。需 Python 3.11、NumPy 与支持 C++17 的 g++。已保留原始训练参数与选型日志，可以跳过以下 trial.py 命令直接重建。编译与仿真不写 V6 或 V7 推理目录。输出 values.npz 与 gate.npz 仍保留 V6 中未入选图的原始数组，专用的 special6.npz 不变。

~~~powershell
python -E -B build/graph7/train.py smooth 0 2 0.993 480 9 7 4 3 6 8 1 2 5 0
python -E -B build/graph7/train.py safe 0 2 0.993 480 7 9 8 3 1 4 6 2
python -E -B build/graph7/trial.py --n 10 --name pilot
python -E -B build/graph7/trial.py --name safe-trial --modes v6 safe --n 8 --offset 813071 --maps 7 9 8 4 3 2 1 6
python -E -B build/graph7/choose7.py
python -E -B build/graph7/trial.py --modes v6 best --styles balanced delivery patient rush team neural --n 16 --offset 2853510 --maps 9 7 4 2 6 --name recheck
python -E -B build/graph7/choose7.py --final
python -E -B build/graph7/verify7.py
~~~

原始轨迹逐份摘要与结果摘要见 audit.json。C++ 依赖位于 v6/src。详见 selection.json 中的两轮逐图选型增量以及 final.json 中的复核增量。
