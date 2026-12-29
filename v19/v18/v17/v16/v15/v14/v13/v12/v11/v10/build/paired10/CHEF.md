# 双锅隔墙图的厨师侧实验

本组固定在烹饪区，双方角色互换各跑一局。生成图和交叉伙伴由 run.py 同一环境加载，只使用 compact 和两个进程。所有模式与 base 比较。

在首轮的 18 个配对样本中，主动提早接盘损失 12 单，固定优先一锅损失 9 单。开发阶段等到即将出锅才取盘，且两锅都在烹饪时把多余洋葱转存到本侧柜台，模式 5 在 24 对中增加 6 单。该方案封装为 chef_final.py，模式 10 在五张独立生成图上复核 40 对，369 降至 355。进一步限制为两锅均已出锅且缺盘至少 9 步的模式 11，18 对均未改变得分。建议沿用基准。

各轮 JSON 的 lost 顺次记录已经出锅的步数、已有成汤但厨师未持盘且桥上无盘的步数、已有成汤且桥上有盘的步数、两锅各有两个洋葱的步数、厨师空手且桥上有物品的步数。第一轮 drift 已出锅的 640 步里 533 步未持盘且桥上无盘，cargo 的对应数字是 622 和 23。该信号区分了供料与接盘困难，无法据此确定具体因果。

从项目根目录运行以下命令。

    python -E -B build/paired10/chef_run.py cook --boards h1030001 h1030002 h1030003 --modes 0 1 2 3 4
    python -E -B build/paired10/chef_run.py rescue --boards h1030002 h1030004 h1030005 h1030006 --users drift neural direct --modes 0 5 6 7 8 9 --seed 154881134
    python -E -B build/paired10/chef_run.py chef_valid --boards h1030101 h1030102 h1030103 h1030104 h1030105 --users spark porter weave patient --modes 0 10 --seed 154212311
    python -E -B build/paired10/chef_stalled.py chef_late --boards h1030201 h1030202 h1030203 --users drift neural direct --modes 0 11 --seed 169016485
    python -E -B build/paired10/chef_summary.py
    python -E -B build/paired10/report.py chef_late
