# V8 隔墙供货实验

本目录保留隔墙厨房的开发实验。最终使用 relay_handoff.py，文件 SHA-256 为 37c6b0708e86f5eb2378d5c1cfee18c55cabdad5d39c29ddffcb7947b8c1d91c。将其放入提交目录和 manifest.txt，在 Episode.act 已确认双人预测偏离后的分支开头调用以下函数。其余逻辑沿用原版。

~~~python
import relay_handoff
action = relay_handoff.response(self, z, obs["remaining"])
if action is not None:
    return action
~~~


## 单项对照

在 V8 复现包目录运行，使用与主实验相同的 Python 和 NumPy。脚本按文件位置读取 base/ 中冻结的 V7-S，并从 v7/v6/ 或同级的 ../lab4-v7/v6/ 查找开发用搭档及地图生成器。运行会覆盖对应实验 JSON，建议在副本中运行。test.json 和 rule.json 各行的 versions 为 [0,88]，orders[0] 属于原版，orders[1] 为加上此模块的结果。并行任务顺序和用时可能不同。

~~~powershell
python -E -B build/handoff8/tune.py test
python -E -B build/handoff8/tune.py rule
~~~

紧凑模拟器固定 400 步，配对使用相同环境、起点和搭档随机流。每张图均切换双方编号，每局被测策略都在供货侧。测试新起点与开发阶段分开，部分搭档在开发期使用过。本次对照未加入其他 V8 改动。以下数据不能换算为整体 OJ 分数。

| 测试 | 对数 | V7-S | 加入隔墙补货 | 净增订单 |
|---|---:|---:|---:|---:|
| forced_coord 学习型 | 128 | 14.2344 | 15.2500 | +130 |
| known-handoff 学习型 | 128 | 7.4844 | 7.9844 | +64 |
| 学习型总计 | 256 | 10.8594 | 11.6172 | +194 |
| 规则型总计 | 96 | 12.4583 | 12.3125 | −14 |

学习型共 72 胜、164 平、20 负。按网络统计，neural 多 136 单、team 多 63 单、rush 少 3 单、hold 少 2 单。规则型下降全部来自 forced_coord。真实陌生搭档的行为分布仍未知。

## 开发筛选

以下命令可选。依次对应原方案诊断、快速供货与接收、阻止过量投放、库存节奏、最短路径交接、提前取盘、短隔墙交接位置、长隔墙补给排序和四轮切换条件筛选。baseline 会另写逐步诊断轨迹。

~~~powershell
foreach ($mode in 'baseline','dev','r1') {
  python -E -B build/handoff8/trial.py $mode
}
foreach ($mode in 'supply','s2','c1','s3','s4','h1','h2','h3','h4') {
  python -E -B build/handoff8/tune.py $mode
}
~~~

生成图开发种子为 87100 至 87103。重做每轮的参数列表见 runs.py 和 tune.py。探测阶段的其他模块无需进入提交目录。
