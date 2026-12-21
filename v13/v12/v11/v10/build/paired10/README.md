# V10 跨墙接力与通道分工实验

## 测试范围

以 V9-R 的 base 为基准。所有比较在本地 compact 环境运行 400 步，每个地图、队友和起点组合测试两个角色，版本之间共用所有种子。试验从 lab9.peer 和 extra9.labextra.peer 读取既有开发网络。规则策略使用 policy_lib.greedy。它们都不进入候选模块。运行脚本限定 4 个进程，不加载 JAX。

已知地图和自配合仍按 V9-R 处理。实验入口在陌生搭档使联合轨迹失配后调用，且仅处理 a.unseen 为真的局面。模块利用当前厨房的静态距离、实时位置、锅和手持物，以及本局队友动作的预测误差。

## 最终复核与结论

**当前候选不建议纳入 V10 提交。** 独立的 8 张新图、4 种伙伴、双角色共 64 对，原版 433 单，候选 429 单，2 胜 57 平 5 负。18 局改变过动作，共 105 步。四张瓶颈图同为 238 单，四张多房间图从 195 降至 191。按队友分组，porter 增 1 单，spark 减 1 单，weave 减 4 单，patient 持平。局部的送达时间缩短，仍可能被队友放弃近处任务和本方临时改路的代价抵消。

## 实验接入方式

只需 shortcut10.py。若决定接入，在 responder.py 导入 shortcut10，将 Responder.policy 的末行 return action 换为下面的调用。保留现有的已知图和单锅提前返回。

    return shortcut10.adjust(self, z, remaining, action)

模块要求所有工作点彼此可达，不启用环图和隔墙分工图。若洋葱到锅的最短距离至少 7 步，且利用可从两侧接触的柜台能缩短至少 2 步，才进一步检查是否可以交接。仅在自己持有洋葱、队友空手、两口锅都还需补料、对方位置更接近锅时考虑递送。额外判断两人同时走向柜台的时间成本。

当独立动作预测器的最低近期误差超过 17% 且至少已有约 12 步观察时，允许主动改动。递出后先去做下一项工作，避免立即拿回自己放下的物品。若九步后队友仍未接手，余下时间恢复原有策略。预测误差、待接物和回退标记都只存在单个 Responder 对象上。几何缓存仅以厨房为键。

## 已完成的探索

| 试验 | 配对数 | 结果 |
|---|---:|---|
| first | 32 | 直接交接净减 13 单。强制捡取柜台物品会形成重复取放，另两个模式分别净减 136、140 单。 |
| second | 32 | 只送洋葱、送其他材料两种受控接力均净增 3 单。两种预先撤到岔路口的方法均净减 18 单。 |
| transfer_valid | 48 | 上述两项接力移至 6 张新图后净减 3、5 单。 |
| roles | 32 | 两锅取料和出餐总距离悬殊时，尝试优先处理较近的锅并改变接盘时机，四种模式均回退。 |
| adapt | 32 | 根据预测误差筛选接力时机，模式 14 净变化为 0，模式 15 净增 1 单。全程取盘预测净减 17 单。 |

final 从 1027000 开始，分别取前 4 张通过上述静态距离筛选的多房间图和瓶颈图。它和前面所有实验的地图及起点均不重合。模式 20 直接使用单文件入口。本轮只覆盖两类图中的长距离供料布局，不能据此推断正式 OJ。

## 复现

在 V10 项目目录运行。脚本优先使用随包的 v9，再回退到同级 lab4-v9。每轮 JSON 记录运行参数、订单数、调整动作次数、各版本运行耗时和最大单批耗时。共享纯函数缓存影响墙钟用时，不建议将这些数字当成独立冷启动结果。

    python -E -B build/paired10/run.py first --boards m1024001 b1024006 m1024015 b1024010 --n 1 --modes 0 1 2 3
    python -E -B build/paired10/run.py second --boards m1024001 b1024006 m1024015 b1024010 --users drift coop delivery team --modes 0 4 7 8 9
    python -E -B build/paired10/run.py transfer_valid --boards m1025001 b1025016 m1025010 b1025017 m1025019 b1025031 --users spark weave porter patient --modes 0 4 7 --seed 162307189
    python -E -B build/paired10/run.py roles --boards m1024102 b1024103 m1024103 b1024106 --users coop drift neural balanced --modes 0 10 11 12 13 --seed 157890377
    python -E -B build/paired10/run.py adapt --boards m1025001 b1025016 m1025010 b1025017 --users neural coop drift delivery --modes 0 14 15 16 17 --seed 163906212
    python -E -B build/paired10/run.py final --boards m1027005 b1027015 m1027010 b1027023 m1027013 b1027026 m1027023 b1027032 --users spark weave porter patient --modes 0 20 --seed 172108922
    python -E -B build/paired10/report.py first second transfer_valid roles adapt final
    python -E -B build/paired10/verify.py
