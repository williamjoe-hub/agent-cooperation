# 固定几何网络与环路停滞试验

课程开发包的 policy_lib.ReferenceAgent 提供了一种按地图签名取权重的实现，展开 26 通道，依次通过两层 tanh 和 6 个动作的 softmax。如果缺少该布局的权重，就用规则。课程说明只确认有未公开参数的学习型搭档。这里独立训练同类结构的代理，用于切换搭档分布，不能据此确定评测系统实际用的网络。

## 独立搭档

在公开图 1、3、4、5、6、7、9 上逐图从头训练，不导入其他搭档权重。fixed.py 用本目录的工作站启发式产生 38 局、每局双方各 400 步的示范，给执行动作添加噪声。以目标动作训练两层各 80 单元的 tanh 分类器，每图 30,400 个标签。剔除示范中恒定的输入列，训练结束后重新展开为 26 通道的完整第一层权重，缺失行补零。以温度 1.0、0.45、1.35 分别采样，记作 fixed、decisive、broad。三种温度共享同一张图的权重。

adjust.py 从每图 fixed 网络继续共享策略自博弈。14 轮，每轮 20 局，每局 400 步，每图 112,000 次交互，七图共 784,000 次。回报为订单加 0.65 倍折扣势能差。折扣系数 0.988。按相同步数跨 20 局中心化回报，使用裁剪至 0.84 至 1.16 的策略比值目标，熵系数 0.012，每轮更新 3 遍。仅优化 actor，没有训练 critic。rl*.json 保存实际交付数及权重摘要，训练奖励不进入以下成绩。不同图训练效果差异较大，多房间图的网络尤其弱。这些网络仅作本地诊断。

## V9-R 与 V11

probe.py 从各自 ZIP 核对对应解压目录，两个版本在独立进程池内运行。使用紧凑转移模型，角色互换且隔局交换出生位置，双方用相同起点和采样随机数。各地图和搭档的样本数固定，以下为选定七图订单简单合计。它们没有按赛道权重合成分数，不能换算正式成绩。

| 搭档 | 对数 | V9-R | V11 | 变化 |
|---|---:|---:|---:|---:|
| 三种课程规则 | 168 | 2,258 | 2,257 | −1 |
| 七个逐图监督网络，三种温度 | 252 | 1,695 | 1,804 | +109 |
| 七个自博弈微调网络 | 168 | 1,280 | 1,249 | −31 |
| 其中短环图 coord_ring | 24 | 200 | 119 | −81 |

短环图微调网络下，V11 的 24 对中有 3 胜 20 负 1 平。监督网络三种温度的短环试验里，完整紧凑状态与上一步完全相同的步数从 1,299 增到 6,983，共 14,400 步。静止也可能是主动等待。V11 在这类搭档上呈现局部退步，尚不能说明正式下降的原因。

## 环路恢复

grit12.py 是开发分支。模式 3 在连续 28 步锅计时与投料进度保持不变时，将另一名厨师当前所占格作为暂时障碍，调用已有的 robust.alone 寻找单人出餐路线。若预计下一步有人挡住，则放弃旧路线，交还原策略。对方放下洋葱且锅有进展、或成功盛汤时恢复合作。模式 4 等待 43 步。route12.py 导出模式 3，仅在公开的中长环上启用。模式 5 为该导出实现。

首轮每图 18 对，模式 3 在 counter_circuit 增 43 单、known-ring 增 9 单、短环图少 3 单，故不应用于短环。换种子复核时，每张图 96 对，包括四种固定几何策略和 balanced、delivery。counter_circuit 合计 483→684，known-ring 合计 852→867。两种课程规则未变化。在 counter_circuit，四种固定几何策略分别增加 49、56、52、44 单。这四种策略有共同的示范数据，不能把它们视为四个独立的强搭档。known-ring 里的 broad 少 7 单。复核日志见 confirm.json。

## 复现

从工程根目录运行。重建两版后才运行对照。以下顺序会更新对应日志。此前单图型网络的独立训练在本目录完成，运行时只需 NumPy 及工程内的公开开发文件。

```text
python -E -B build/drift12/probe.py rules --maps 3 7 9 1 4 5 6 --n 4
python -E -B build/drift12/fixed.py
python -E -B build/drift12/probe.py nets --maps 3 7 9 1 4 5 6 --names fixed decisive broad --n 6
python -E -B build/drift12/adjust.py
python -E -B build/drift12/probe.py testpg --maps 3 7 9 1 4 5 6 --names adjusted --n 12 --seed 4011191
python -E -B build/drift12/escape.py escape --n 3
python -E -B build/drift12/escape.py confirm --maps 4 6 --names fixed adjusted broad decisive balanced delivery --modes 0 3 4 --seed 8552801 --n 8
python -E -B build/drift12/escape.py transfer --maps 4 6 --names birch cedar oak team coop neural direct plain drift patient --modes 0 5 --seed 915148 --n 4
python -E -B build/drift12/escape.py check --maps 4 6 --names adjusted fixed broad decisive --modes 3 5 --seed 8552801 --n 3
```

另用旧网络 birch、cedar、oak、team、coop、neural、direct、plain、drift 和规则 patient，两个公开环图合计 160 对，从 1,568 提高到 1,575，10 胜、5 负、145 平。counter_circuit 增 5 单，known-ring 增 2 单。48 对导出检查中模式 5 和模式 3 每局一致。以上的环路恢复数据均为 V9-R 叠加单个模块的消融。

追加检查将同一模块叠加在 V11，换种子后每图 36 对，counter_circuit 从 246 增为 266，known-ring 从 332 增为 333。该对照使用以下命令复现。

```text
python -E -B build/drift12/with11.py combo --maps 4 6 --names fixed adjusted broad drift oak patient --modes 0 5 --n 3 --seed 777351
```

## V12 冻结后独立检验

hold12.py 在同一批七张公开图上，重新生成带噪示范、初始化两层网络、采样自博弈并微调。监督和微调的随机种子在原有基础上分别增加 9,180,531 和 9,217,833。每图只采样一种新权重。自博弈末轮每局交付均值按 1、3、4、5、6、7、9 排列为 0、14.75、7.95、8.25、0、1.55 和 1.05，包含很弱的搭档。

holdtest.py 每图选取 16 个互异的双人初始位置与朝向组合，和 testpg 里每图的 12 个起始状态无交集。固定出生格的图允许改变朝向或交换玩家。每个组合互换待测角色再跑一局，V9-R 和 V12 使用同样的初态和搭档随机数。每图有 32 对，七图共 224 对。脚本核对 ZIP 与源码一致、两版对应的搭档权重摘要相同。holdout/summary.json 另附 20,000 次分层自助抽样的均值差区间。每图按起始组合采样，保留两角色的配对。该区间仅反映当前地图与网络的起点采样变动，无法反映未测试的搭档和地图。

```text
python -E -B build/drift12/hold12.py
python -E -B build/drift12/holdtest.py
```


对比的 V9-R 和 V12 的 SHA-256 前八位分别为 d5bcfc18 与 10e20725。试验按订单数比较，胜平负从 V12 的角度统计。

| 公开图 | V9-R | V12 | 变化 | 胜 | 平 | 负 |
|---|---:|---:|---:|---:|---:|---:|
| coord_ring | 20 | 20 | 0 | 0 | 32 | 0 |
| asymm_advantages | 569 | 624 | +55 | 23 | 3 | 6 |
| counter_circuit | 131 | 137 | +6 | 15 | 7 | 10 |
| known-open | 240 | 265 | +25 | 15 | 9 | 8 |
| known-ring | 183 | 190 | +7 | 11 | 12 | 9 |
| known-bottleneck | 83 | 136 | +53 | 19 | 6 | 7 |
| known-multiroom | 20 | 117 | +97 | 30 | 1 | 1 |
| 总计 | 1,246 | 1,489 | +243 | 113 | 70 | 41 |

V12 在角色 0 增 157 单，在角色 1 增 86 单。平均每局较 V9-R 多 1.085 单，分层抽样的 95% 区间为 +0.777 至 +1.393。known-multiroom 贡献约 40% 的收益。全局连续两步紧凑状态相同的记录从 12,313 次增加到 13,581 次，部分局仍有长时间停滞风险。这一轮主要衡量固定公开图上应对另一组不同强度网络的稳定性，不能直接推断正式成绩。

