from pathlib import Path
import json
D=Path(__file__).resolve().parent
s=json.loads((D/'results.json').read_bytes())
description={'weak':'弱搭档','mild':'轻至中等干扰','normal':'正常搭档','fresh':'新图','last':'更换搭档与起点','gaps':'瓶颈干扰复核'}
text="""# 搭档活动不足时的独立规划

候选文件 `passive12.py` 在 V9-R 的 Responder.policy 最前面调用。只有地图全部工位连通、两口锅、非环路且无分隔交接墙，才会考虑切换。用本局搭档手中物品变化的折扣频率、位置停滞和此前动作的预测误差来估计是否需要临时独立规划。公开瓶颈图的进出路线需要过一个单格通道，搭档长时间无有效操作时更早开始独立规划。其他布局保守触发。只要触发条件成立，即使搭档仍在工作，也可能中断原计划。

沿用 V9-R 的 robust.alone 搜索，将搭档当前所占格视作不可用，最多模拟 145 步，缓存前 30 步。搜索处理投料、取盘和交付。若自己的位置、手中物品、锅或台面状态与预测不符，会取消旧路线。恢复正常互动时清空临时计划。代码仅从给定的可见状态和本局历史中获取信息。

## 试验口径

所有比较用同一个 V9-R 基线，0 为原版，12 为候选。只在紧凑模拟器内进行。每个场景双角色测试，奇数序号交换初始站位，双方共用环境、搭档与动作扰动种子。脚本先读取 V9-R 的 Agent，再在 Responder.policy 入口接入候选，历史搭档使用同级或内嵌 V11 与 V10 中的实验库。5 号为公开开阔图，7 号为公开瓶颈图，9 号为公开多房间图。

|条件|配对局数|V9-R|候选|每局差值|95% 区间|胜 / 平 / 负|触发局数|
|---|---:|---:|---:|---:|---|---|---:|
"""
for k,row in s.items():
    r=row['all']
    text+=f"|{description[k]}|{r['n']}|{r['v9r']}|{r['candidate']}|{r['effect']:+.3f}|{r['interval'][0]:+.3f} 至 {r['interval'][1]:+.3f}|{' / '.join(map(str,r['wtl']))}|{r['intervened']}|\n"
text+="""
区间按地图和起点组合分组，合并同组的多个伙伴与双角色，有放回重采样 6,000 次。结果只衡量这些固定地图和搭档上的表现。干扰测试人为降低了部分搭档的行动质量，不能据此推断正式成绩。新图和未加干扰的正常组仍有不确定性。各组合使用的网络存在重叠，不累加为综合成绩。

### 干扰定义

- idle 全程等待。wander 每步从六个合法动作编号中均匀抽取。
- daze 每步有 58% 概率以均匀随机动作替换。slow 每步有 57% 概率改为等待。
- 名称以 _idle 结尾的搭档在每个 20 步窗口有 58% 概率暂停。_weak 有 62% 概率进入受扰窗口，受扰时每步以 55% 概率使用随机动作，其余等待。
- _mess 每步有 12% 概率改为随机动作，另有 16% 概率改为等待。_break 每个 20 步窗口有 29% 概率暂停。

### 复现

从复现工程根目录先重建 V9-R 的 base 目录。以下实验会更新当前目录中的同名日志，建议在副本中运行。check、compare 为开发轮，扫描多组触发条件，详见各自 JSON 的 config 字段。其余轮使用冻结后的 passive12.py。已保存的日志可直接用最后两条命令复算。
```text
"""
for k in s:
    c=json.loads((D/(k+'.json')).read_bytes())['config']
    text+=f"python -E -B build/solo12/runner.py {k} --n {c['n']} --seed {c['seed']} --maps {' '.join(c['maps'])} --peers {' '.join(c['peers'])} --modes 0 12\n"
text+="python -E -B build/solo12/summary12.py\npython -E -B build/solo12/note.py\n```\n"
(D/'README.md').write_text(text,encoding='utf8')
