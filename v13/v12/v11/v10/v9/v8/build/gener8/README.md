# 生成图中与陌生搭档的交叉协作

所有回合在本地紧凑转移模型上进行，每局 400 步，双角色各两个起点。第二个起点交换玩家出生位置。只使用已有的 rush、team 和早期 neural 网络。行为克隆网络和随机数只在开发模拟器中使用。所有对照在地图、起点、角色、搭档、随机数与步数上逐一配对。下列数字不能折算为正式综合成绩。

## 改动

测试六控制器配合、直接依照分工行事、临时独立寻路、按食材和持盘分工预测搭档、动态绕行和死胡同避让。intro 提供首轮基线，first、flow 与它共用初始条件。独立绕行的 solo 在首批多房间图 16 对中多送 12 单，扩到另一批 80 对后共少 54 单。估计持盘时间的 flow 在首批开放图的 16 对中多送 6 单，换图换搭档后在 clear 中少送 7 单。

passage8.py 对连通布局逐个移除地板格判断是否断开。至少五处会导致断开时，先观察搭档，连续有 17 次以上的动作观测且短期误差不低于 32% 时，尝试绕开搭档的当前格，寻找 118 步以内的独立交付路线。实际只保留前 28 步，物品、锅、位置不符预期或下次行动会撞向搭档时立即放弃。找不到路线就由原有策略决定。试验期 wide 在事先筛出的多房间布局上调用同一算法。把这条规则放宽到开放图、瓶颈图、环形图，144 对少送 21 单，所以保留割点限制。

corridor.py 用于修复两人同时挤入狭道的情况。自己空手、身旁的搭档有货，且准备退向只能容纳 5 格或更少的侧道时，优先退向更宽的分支，并在搭档未跟进时短暂停留。该规则从观察到的失败轨迹提出，种子 86446 只能用于解释机制。图中正在端洋葱的搭档在我方后面，若两人一同进入尽头将无法互换位置。原先两次零单，改动后两次各 8 单。

## 数据与复算

trials.json 保存逐局原始记录，summary.json 保存配对分组和代码摘要。独立测试脚本先放置冻结策略 base/ 与 v6/ 旧网络。在当前目录运行下列命令。直接复算汇总只运行最后一条即可。若重跑，单批输出的 jsonl 文件会优先于原记录。

~~~powershell
python -E -B probe.py intro --count 4
python -E -B probe.py first --count 4 --families multiroom ring bottleneck open --names team --modes joint driver solo
python -E -B probe.py passage --first 86212 --count 10 --families multiroom --names neural team --modes base mixed solo
python -E -B probe.py testmode --first 86212 --count 10 --families multiroom --names neural team --modes wide short
python -E -B probe.py flow --count 4 --families open bottleneck ring multiroom --names team --modes flow edge
python -E -B probe.py confirm --seed 760000 --first 86400 --count 10 --families multiroom --names neural team --modes base wide
python -E -B probe.py clear --seed 770000 --first 86420 --count 8 --families open --names team neural --modes base flow
python -E -B probe.py spread --seed 880000 --first 86228 --count 6 --families open bottleneck ring --names team neural --modes base wide
python -E -B probe.py checkrelease --seed 1200000 --first 86440 --count 12 --families multiroom --names team neural rush --modes base release
python -E -B probe.py pocket --seed 1200000 --first 86440 --count 12 --families multiroom --names team neural rush --modes pocket
python -E -B probe.py extra --seed 1260000 --first 86464 --count 8 --families multiroom --names rush team neural --modes base pocket
python -E -B collect.py
~~~

## 留出地图的复核

| 方案 | 地图种子 | 对数 | V7-S | 候选 | 净增加单数 |
|---|---|---:|---:|---:|---:|
| wide | 86212 至 86221 | 80 | 8.4625 | 8.7125 | +20 |
| wide | 86400 至 86409 | 80 | 7.0625 | 7.1375 | +6 |
| release | 86440 至 86451 | 144 | 6.6181 | 6.7500 | +19 |
| pocket | 86440 至 86451 | 144 | 6.6181 | 6.9236 | +44 |
| pocket | 86464 至 86471 | 96 | 7.5417 | 7.7500 | +20 |

release 是限定地图拓扑后的 wide，pocket 在 release 基础上增加死胡同避让。86440 至 86451 曾用于排查失败，最后一行换了地图和起点，仍使用相同的三种已有网络。相比 V7-S，最后一组 team 增加 18 单，neural 增加 13 单，rush 减少 11 单，总共 32 胜、46 平、18 负，零单从 2 局减少至 1 局。测试包含多房间地图，在其他拓扑上禁用这套组合，不将此处的均值直接推广到所有生成图。全目录共 2,080 个单策略回合，其中含筛选失败的尝试。
