# 环形厨房的单向绕行与取盘

在紧凑模拟器中，角色、起点和搭档随机种子逐一配对。对照为 base/ 的 V7-S。每个角色各运行 n 局，每局 400 步，每隔一局交换出生位置。所有分支只在角色已进入陌生搭档的备用策略、厨房为窄环时尝试干预。模型权重只在外部测试搭档中使用。本目录未参与新一轮留出集的评估。

- init 对应库存过多时放下多余洋葱、提前取盘、顺时针行进和堵塞时单向绕行。模式 20 要求在部分原料运输阶段保持同一方向，24 对共少送 70 单。
- stall 在双方手持物、台面与锅状态连续未变时才介入。30、31 尝试在有熟汤却没有盘子时主动供盘，触发门槛为 5 与 10 步。33、34、37、39、40 以相对位置选择绕行方向，限制动作时间和手中物品。模式 31 的 72 对共多送 2 单，其余均退步。
- carry 对带汤送出或带盘取汤的动作使用当前队友格作为障碍；54 还包含带洋葱补锅的动作。

复现时先恢复 base/ 与 v7/v6/，再从 V8 根目录运行下列命令。

~~~powershell
python -E -B build/extend8/probe.py init 4,6 3 5332130 team,neural 0 1 4 10 11 20 22
python -E -B build/extend8/probe.py stall 4,6 6 5354130 team,neural,plain 0 30 31 33 34 37 39 40
python -E -B build/extend8/probe.py carry 4,6 5 5392410 team,neural,plain 0 50 51 52 53 54
python -E -B build/extend8/probe.py check 6 10 5410190 team,neural,plain 0 51
python -E -B build/extend8/results.py
~~~

复查仅针对 known-ring 的模式 51。手中有汤、对方难以预测且工作状态连续 6 步未变时，尝试避开对手所在格送餐。开发测试 30 对净增 7 单，更换起点后 60 对净增 2 单，分队友为 team −1、neural +3、plain 0。两轮表现差距较大，保留原版决策。合计 1,224 局包含对照。
