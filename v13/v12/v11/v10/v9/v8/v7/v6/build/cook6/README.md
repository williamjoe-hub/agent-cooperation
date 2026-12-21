# 陌生搭档与交接图掌锅侧的补充对照

本目录只测掌锅侧。测试从冻结的 V5 加载策略，在独立进程中替换供料判断函数以试验不同处理方法。使用可见状态的紧凑转移模型，每局 400 个动作对。地图来自公开的 forced_coord、known-handoff 和指定种子的生成交接图。每组内对齐初始位置、角色和随机数。三格交接台不干预。每批的搭档和起点可能不同，不将各批直接汇总为正式评测的分数。

首先测试看到队友动作难以预测后主动掌勺。wait 选择优先完成已投料的锅，保留最后一个洋葱空位直到观察到可拿的盘子或搭档手中的盘子。near 优先选近锅。waitwalk 在等盘子的时候先走到锅前。selected 仅在两口锅中一锅已开始煮、另一锅只差一颗洋葱且看不到盘子时切换到 wait。这里的 selected 是预选候选。脚本已始终保留 base 用于逐局比较。

| 批次 | 搭档与地图 | 方案 | 配对局数 | V5 均值 | 候选均值 |
|---|---|---|---:|---:|---:|
| test1 | 本地行为克隆，公开图及 10 张生成图 | wait | 48 | 6.917 | 7.479 |
| test2 | 本地行为克隆，公开图及另 10 张生成图 | wait | 72 | 7.569 | 7.639 |
| test4 | 三个网络，公开图及 7 张生成图 | wait | 54 | 9.056 | 8.685 |
| confirm | 本地行为克隆，公开图 | selected | 8 | 10.250 | 10.750 |
| confirm | 本地行为克隆，另 20 张生成图 | selected | 80 | 5.913 | 5.613 |
| repair | 本地行为克隆，公开图及 10 张生成图 | juggle | 48 | 6.917 | 6.979 |
| late | 本地行为克隆，公开图及另 20 张生成图 | late55 | 66 | 6.242 | 6.258 |

换搭档后，原先的收益没有稳定复现。confirm 的生成图两版同为 12 局零单。供料者如果不拿盘子，长期保留空位仍会卡住。实验只用于策略开发。各 JSON 保存完整配对结果。idle 是所有锅的状态保持不变的最长连续步数。triggers 只为部分试验探针计数，不能用于判断 selected 是否切换。

在复现包根目录运行以下命令。试验使用 v5/src 及 v5/logs 的本地行为克隆网络。test4 还使用 build/zoo6 的 rush 和 team 两个开发搭档。

~~~powershell
python -E -B build/cook6/bench.py --n 6 --public --out trial
python -E -B build/cook6/bench.py --n 4 --public --modes base basic wait hold near --out test1
python -E -B build/cook6/bench.py --n 6 --public --maps 61210 61220 --offset 2640800 --modes base wait near waitnear --out test2
python -E -B build/cook6/bench.py --n 5 --public --maps 61200 61212 --modes base wait waitmove waitswap waitfree --out test3
python -E -B build/cook6/bench.py --n 2 --public --maps 61210 61217 --modes base wait waitwalk waitwalkrush --styles neural team rush --offset 3785228 --out test4
python -E -B build/cook6/bench.py --public --n 4 --maps 61220 61240 --styles neural --offset 4125891 --modes base selected --out confirm
python -E -B build/cook6/bench.py --public --n 4 --maps 61200 61210 --styles neural --modes base juggle clear keep --out repair
python -E -B build/cook6/bench.py --public --n 3 --maps 61220 61240 --offset 4155810 --modes base late55 --out late
~~~

最后两组只干预两口锅同时煮好、队友和可见柜台中都没有盘子的情形。juggle 在连续观察到 12 步后尝试搬动洋葱，clear 只把洋葱转到掌锅侧，keep 在此基础上持有物品一段时间。三种变体的公开图合计各减少两单。晚介入方案 late55 把 juggle 的门槛改为 55 步，另用不同的起点种子。66 对回合中仅 1 胜、1 负、64 平，零单局均为 8 次。现有证据不足以支持替换掌锅策略。
