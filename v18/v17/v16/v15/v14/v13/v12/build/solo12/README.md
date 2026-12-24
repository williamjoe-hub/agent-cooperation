# 搭档活动不足时的独立规划

候选文件 `passive12.py` 在 V9-R 的 Responder.policy 最前面调用。只有地图全部工位连通、两口锅、非环路且无分隔交接墙，才会考虑切换。用本局搭档手中物品变化的折扣频率、位置停滞和此前动作的预测误差来估计是否需要临时独立规划。公开瓶颈图的进出路线需要过一个单格通道，搭档长时间无有效操作时更早开始独立规划。其他布局保守触发。只要触发条件成立，即使搭档仍在工作，也可能中断原计划。

沿用 V9-R 的 robust.alone 搜索，将搭档当前所占格视作不可用，最多模拟 145 步，缓存前 30 步。搜索处理投料、取盘和交付。若自己的位置、手中物品、锅或台面状态与预测不符，会取消旧路线。恢复正常互动时清空临时计划。代码仅从给定的可见状态和本局历史中获取信息。

## 试验口径

所有比较用同一个 V9-R 基线，0 为原版，12 为候选。只在紧凑模拟器内进行。每个场景双角色测试，奇数序号交换初始站位，双方共用环境、搭档与动作扰动种子。脚本先读取 V9-R 的 Agent，再在 Responder.policy 入口接入候选，历史搭档使用同级或内嵌 V11 与 V10 中的实验库。5 号为公开开阔图，7 号为公开瓶颈图，9 号为公开多房间图。

|条件|配对局数|V9-R|候选|每局差值|95% 区间|胜 / 平 / 负|触发局数|
|---|---:|---:|---:|---:|---|---|---:|
|弱搭档|144|709|797|+0.611|+0.153 至 +1.111|63 / 55 / 26|140|
|正常搭档|180|1674|1682|+0.044|-0.022 至 +0.106|13 / 158 / 9|51|
|新图|112|1020|1024|+0.036|-0.054 至 +0.125|8 / 101 / 3|33|
|轻至中等干扰|84|578|604|+0.309|-0.024 至 +0.667|28 / 44 / 12|71|
|更换搭档与起点|144|1209|1221|+0.083|-0.042 至 +0.222|21 / 111 / 12|65|
|瓶颈干扰复核|80|602|625|+0.287|+0.163 至 +0.388|33 / 24 / 23|80|

区间按地图和起点组合分组，合并同组的多个伙伴与双角色，有放回重采样 6,000 次。结果只衡量这些固定地图和搭档上的表现。干扰测试人为降低了部分搭档的行动质量，不能据此推断正式成绩。新图和未加干扰的正常组仍有不确定性。各组合使用的网络存在重叠，不累加为综合成绩。

### 干扰定义

- idle 全程等待。wander 每步从六个合法动作编号中均匀抽取。
- daze 每步有 58% 概率以均匀随机动作替换。slow 每步有 57% 概率改为等待。
- 名称以 _idle 结尾的搭档在每个 20 步窗口有 58% 概率暂停。_weak 有 62% 概率进入受扰窗口，受扰时每步以 55% 概率使用随机动作，其余等待。
- _mess 每步有 12% 概率改为随机动作，另有 16% 概率改为等待。_break 每个 20 步窗口有 29% 概率暂停。

### 复现

从复现工程根目录先重建 V9-R 的 base 目录。以下实验会更新当前目录中的同名日志，建议在副本中运行。check、compare 为开发轮，扫描多组触发条件，详见各自 JSON 的 config 字段。其余轮使用冻结后的 passive12.py。已保存的日志可直接用最后两条命令复算。
```text
python -E -B build/solo12/runner.py weak --n 4 --seed 839736 --maps 5 7 9 --peers idle wander direct_weak porter_daze shared_idle weave_slow --modes 0 12
python -E -B build/solo12/runner.py normal --n 3 --seed 17601317 --maps 5 7 9 --peers porter spark weave cargo hold delivery patient cedar birch oak --modes 0 12
python -E -B build/solo12/runner.py fresh --n 2 --seed 19264836 --maps b499133 b499134 b499135 o499133 o499134 m499133 m499134 --peers spark drift coop balanced --modes 0 12
python -E -B build/solo12/runner.py mild --n 2 --seed 522222 --maps 5 7 9 --peers drift_mess coop_mess helper_break steps_break direct_mess plain_break team_break --modes 0 12
python -E -B build/solo12/runner.py last --n 4 --seed 14277151 --maps 5 7 9 --peers rider helper steps neural direct drift --modes 0 12
python -E -B build/solo12/runner.py gaps --n 5 --seed 749295 --maps 7 --peers porter_break cargo_break spark_break direct_break weave_mess hold_mess oak_mess shared_mess --modes 0 12
python -E -B build/solo12/summary12.py
python -E -B build/solo12/note.py
```
