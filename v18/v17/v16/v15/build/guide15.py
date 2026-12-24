"""Prepare usage notes from the frozen tests; all metrics are local."""
from lab15 import *
def main():
    panels=read(R/'logs/summary.json')
    sig=freeze(R/'src')
    table=[]
    for key,title in [('fresh','模仿学习搭档'),('mix','规则与模仿学习搭档')]:
        p=panels[key]
        assert p['archive']==sig
        b=p['b']
        table.append(f"| {title} | {b['base']:.4f} | {b['v15']:.4f} | {b['delta']:+.4f} | {b['ci'][0]:+.4f} 到 {b['ci'][1]:+.4f} | {p['public']['cross']['delta']:+.4f} | {p['new']['combined']['delta']:+.4f} |")
    pg=[]
    for f,n in [('summary','首组策略梯度搭档，7 张图'),('replications','第二、三组，5 张图'),('external','追加两组，5 张图')]:
        e=read(D/'validation'/(f+'.json'))
        a,b=e['sums']
        pg.append(f"| {n} | {e['n']} | {a} → {b} | {(b-a)/e['n']:+.5f} | {e['zeros'][0]} → {e['zeros'][1]} |")
    tr=[]
    for key,title in [('hold','复测原 40 张图'),('outside','追加 40 张新图')]:
        e=read(R/'logs'/(key+'.json'))['all']
        tr.append(f"| {title} | {e['n']} | {e['orders'][0]} → {e['orders'][1]} | {e['mean']:+.4f} | {e['zeros'][0]} → {e['zeros'][1]} |")
    pinned=read(R/'logs/pinned-fresh.json')['summary']
    cold=max(max(r['seconds']) for r in read(R/'logs/cold15.json')['rows'])
    ns=sum(read(p)['config']['cycles']*read(p)['config']['batch']*400 for p in (D/'train').glob('*.json') if p.name!='test7.json')
    assert ns==606720000
    guide="""# 双人厨房协作 · V15-R

[查看六组同步回放](replay.html) · [推理入口](src/submission.py) · [在线协作](src/serve15.py) · [解堵逻辑](src/release15.py) · [新图联合规划](src/branch15.py)

提交时只选项目根目录的 `oj.zip`。从复现包解压后，先运行下方重建命令生成它。本地保留的初版 V15 用于对比。当前建议测试的是本目录的 V15-R。

上一轮用户反馈的正式分数为 12.439，分项为 14.988、11.091、11.912。这里按 V14 对照，实际提交摘要未核实。V15-R 尚无正式 OJ 成绩，目标为超过 13.038。以下测试全部使用本地地图和搭档。

## 如何解读结果

两套测试都覆盖 20 张地图、120 个条件。每个条件各跑 16 个种子，每局 400 步，两个版本配对。综合分按课程的五类地图等权计算，已知图自协作、已知图陌生协作、新图自协作和新图陌生协作分别占 2/7、3/7、1/7、1/7。两套测试采用不同地图与队友，只适合在同一行内比较。区间来自对相同地图内的回合重采样，无法覆盖教师队友、地图选择或 OJ 环境带来的变化。

| 本地测试 | V14 | V15-R | 综合变化 | 变化的 95% 区间 | 陌生协作变化 | 迁移变化 |
|---|---:|---:|---:|---:|---:|---:|
{table}

专项测试只统计双角色实际交付，按回合等权。首组包括两张沿用原策略的地图，详见下方记录。前两行用于复测，追加的两组策略梯度搭档与最后 40 张新图在修订策略确定之后才用于验证。不同样本口径的结果不相加。

| 专项测试 | 配对局数 | 总单数 V14 → V15-R | 每局差值 | 零交付局数 |
|---|---:|---:|---:|---:|
{pg}
{tr}

原始记录见 [两套完整测试](logs/summary.json)、[首组](build/validation/summary.json)、[复测](build/validation/replications.json)、[追加队友](build/validation/external.json)、[新图复测](logs/hold.json) 和 [追加新图](logs/outside.json)。回放取自首组，专门选取不同结果展示局面变化，包含短环厨房大幅退步的案例。

## 策略与取舍

- 在 V14 的 144 个输入上增加 48 个特征，记录三步队友走位预测、相撞风险、锅的相对距离、隔墙传递与直接搬运的时间差。模型只读取本局可见状态。
- 首先尝试与同一策略执行联合计划。队友偏离后再切换。部分公开厨房将新旧策略的动作分值融合。短环厨房只有在长时间没换手、没完成任务或炉灶停滞时才开启融合。遇到占住必经位置的搭档，会试着改变手持物、临时寄存或清台。
- 新图从交付口附近的状态反向估算剩余订单所需时间，在第 17 步重新检查后半局的联合路线。只在完整模拟交付更多时替换原计划。迁移模型在第一版的额外 40 张地图测试中净少 38 单，修订后取消常规接管，新地图与陌生队友配合时仅补充堵塞恢复。首版记录在 [ablation](build/ablation)。
- 六条训练路线共 {ns:,} 步，统计 31 个完整训练任务，不计启动检查、评估和历史版本。最终只随新增策略携带 5 个 aid 权重，其他路线用于比较。模型、地图和脚本摘要见 [集成记录](logs/integration.json)。[动作一致性](logs/equivalence.json) 对照 49,600 步的训练端和 NumPy 推理端，覆盖策略网络，另测整个推理程序。
- 本机单核抽检 {episodes} 局，最大批量耗时 {batch:.3f} 秒，最长条件 {condition:.2f} 秒，峰值工作集 {peak:.0f} MiB，告警 {alerts} 条。较低负载下重测 20 张新图的冷启动，前 19 步中最慢一批 {cold:.3f} 秒。多组任务同时运行时两张图曾超出 5 秒的批次限制，[最高 8.42 秒](logs/cold15-loaded.json)，该批次消耗约 2.14 秒 CPU 时间。实际 OJ 可能受调度和机器负载影响。不同硬件下耗时会变，详见 [单核复测](logs/pinned-fresh.json) 和 [冷启动](logs/cold15.json)。

## 重建与复测

推荐在独立目录中解压复现包，使用 [环境定义](environment.yml) 与 [依赖清单](requirements-local.txt)。Windows 推荐解压到短路径。搭档训练和评估需要课程模拟器相关依赖。推理包只用 Python 标准库和 NumPy。重建会用冻结版本覆盖本目录中的同名推理文件，请在干净副本执行。

```powershell
python -E -B build/rebuild15.py
python -E -B build/scores15.py
python -E -B build/checkpg15.py stats
python -E -B build/repeat15.py stats
python -E -B build/other15.py stats
python -E -B build/hold15.py stats
python -E -B build/outside15.py stats
python -E -B build/replays15.py
```

从头复测时，使用以下命令。单核计时脚本按本机 Windows 环境设计，运行在其他环境时请区分 CPU 绑定是否生效。

```powershell
python -E -B src/verify.py
python -E -B build/run15.py base fresh
python -E -B build/run15.py src fresh
python -E -B build/run15.py base mix
python -E -B build/run15.py src mix
python -E -B build/scores15.py
python -E -B build/checkpg15.py 14 15
python -E -B build/repeat15.py
python -E -B build/other15.py
python -E -B build/hold15.py base src
python -E -B build/outside15.py base src
python -E -B build/pinned15.py
python -E -B build/cost15.py
```

## 重跑训练

重建后的副本可用于离线训练。C++ 训练端使用支持 AVX2 的处理器和 g++，参数见 [训练脚本](build/train15.py)。不同编译器和浮点优化可能改变训练轨迹。若要核验原始提交，请直接用随附权重重建。以下命令会重新生成对应权重与训练日志。

```powershell
python -E -B build/train15.py forge 1 4 5 6 7 9 --group 0 --cycles 2800 --every 700 --compile
python -E -B build/train15.py lane 1 4 5 6 7 9 --group 1 --init 'chef#-1600' --cycles 3000 --every 750
python -E -B build/train15.py aid 1 4 5 6 7 9 --group 2 --init 'stress#-2100' --cycles 2400 --every 600
python -E -B build/train15.py plural 1 4 5 6 7 9 --group 4 --init 'chef#-1600' --cycles 3300 --every 1100
python -E -B build/train15.py adapt 4 7 9 --group 2 --init 'chef#-1600' --cycles 3400 --every 850 --seed 765813
python -E -B build/train15.py atlas open ring multiroom bottleneck --group 3 --cycles 3900 --every 1300
python -E -B build/compare15.py 'forge#-2800' 'lane#-3000' 'aid#-2400' 'plural#-3300'
python -E -B build/integrate15.py
```

独立测试搭档和数据生成入口为 [lab15.py](build/lab15.py)，策略梯度测试搭档脚本支持 `train` 参数。为避免混用不同模型的结果，重新训练搭档后需重新运行对应测试。环境及许可见 [NOTICE](NOTICE.txt) 和 [JaxMARL](THIRD_PARTY_LICENSE_JAXMARL.txt)。OpenAI Codex 参与实现、调试和测试。此目录不含实验报告。

OJ 包 SHA-256 为 `{sig}`。
"""
    (R/'README.md').write_bytes(guide.format(table='\n'.join(table),pg='\n'.join(pg),tr='\n'.join(tr),sig=sig,ns=ns,cold=cold,episodes=pinned['episodes'],batch=pinned['max_wall']['batch'],condition=pinned['max_wall']['condition'],peak=pinned['peak_working_set_mib'],alerts=pinned['alerts']).encode())
if __name__=='__main__':main()


