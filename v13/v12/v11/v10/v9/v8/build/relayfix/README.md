# 短隔墙递盘复核

选用 relay_fixed.py，复制为 relay_handoff.py 即可复用冻结 V8 的调用接口。其余文件均为开发评测用途。

在 forced_coord 的供货侧，发现队友可能站在锅旁对着最上格空柜台持续交互，盘子却在中间一格。若汤已熟且队友空手持续至少 9 步，供货者先暂存多余原料、清空最上格，再把盘子移到该位置。随后有条件时优先在同一格交盘。长隔墙、烹饪侧与双人协作路线保持原样。

## 复核范围

紧凑模拟器运行 400 步，双方编号均衡，以下仅统计 forced_coord 供货一侧。每个搭档 24 对，共用起点和搭档随机流。check_*.json 中 0 为 V7-S，99 为叠加本模块后的结果。plain、early、flex 因用于分析初轮盲测失分，现归入开发样本。下表只在新起点配对复核，不代表新搭档或全图泛化。

| 范围 | 对数 | V7-S | 加入修正 | 净增单数 |
|---|---:|---:|---:|---:|
| 七个学习型网络 | 168 | 13.7976 | 14.8750 | +181 |
| 三个规则搭档 | 72 | 16.2222 | 16.0972 | −9 |

学习型结果为 40 胜、83 平、45 负。总收益集中在 plain 的 198 单，neural 和 team 各增加 8 单，early、flex、hold、rush 分别少 8、19、4、2 单。规则型中 63 平 9 负。

## 命令

从 V8 复现包根目录运行。脚本依赖 base/、build/handoff8/、build/lab8.py、首次训练的三个伙伴模型及 v7/v6/ 原实验环境。脚本覆盖对应同名日志。

~~~powershell
python -E -B build/relayfix/fix.py dev
python -E -B build/relayfix/fix.py rem
python -E -B build/relayfix/fix.py check
~~~

dev 比较截断、迟滞和重置方案，88 表示初版 V8 隔墙策略。rem 探索移盘、改变台面交接位置等方案，模式 13 对应最终方案。check 独立读取 relay_fixed.py 复核。后续 refine、extra 是更长等待条件的附加灵敏度分析，仅供参考，未替换提交候选。diagnosis.json 为临时轨迹，可从复现包省略。
