"""Write the version notes using only the archived paired results."""
from lab16 import *
def fmt(d):
    lo,hi=d['ci']
    return f"{d['base']:.4f} | {d['v16']:.4f} | {d['delta']:+.4f} | {lo:+.4f} 到 {hi:+.4f}"
def main():
    sig=freeze(R/'src')
    sc=read(R/'logs/summary.json')
    rows=[]
    for suite,key in [('模仿学习','fresh'),('规则与模仿学习','mix')]:
        a=sc[key]
        assert a['archive']==sig
        for title,row in [('综合',a['b']),('公开图自协作',a['public']['own']),('公开图陌生协作',a['public']['cross']),
                          ('新图迁移',a['new']['combined']),('新图自协作',a['new']['own']),('新图陌生协作',a['new']['cross'])]:
            rows.append(f'| {suite} | {title} | {fmt(row)} |')
    def line(name,d):
        x,y=d.get('orders',d.get('sums'))
        u,v=d['zeros']
        return f"| {name} | {d['n']} | {x} → {y} | {y-x:+} | {(y-x)/d['n']:+.4f} | {u} → {v} |"
    pg,rep,out=[read(D/'validation'/f'{s}.json')for s in ('summary','replications','external')]
    h,k=[read(R/'logs'/f'{s}.json')['all']for s in ('hold','outside')]
    text='\n'.join(rows)
    timing=read(R/'logs/pinned-fresh.json')['summary']
    loaded=read(R/'logs/cold16.json')['rows']
    maxcold=max(max(x['seconds'])for x in loaded)
    n_checks=0
    for t in ['equivalence','memorycheck','routescheck']:
        vals=read(R/'logs'/f'{t}.json').values()
        assert sum(v['disagree'] for v in vals)==0
        n_checks+=sum(v['n'] for v in vals)
    full=[]
    for p in (D/'train').glob('*.json'):
        x=read(p)
        if x['config']['tag'] not in ('smoke','pre'):full.append(x)
    steps=sum(int(v['trace'][-1][1]) for v in full)
    assert len(full)==37 and steps==1004160000
    m=sc['fresh']
    least=min((r['mean'],r['map'],r['partner'],r['role'])for r in read(R/'logs/src-fresh.json')['rows']if r['role']!=-1)
    warnings=sum(len(s['timing']['warnings']) for s in sc.values())
    content=f"""# 双人厨房协作 · V16

[九组同步回放](replay.html) · [推理入口](src/submission.py) · [队友判断](src/switch16.py) · [新图动作选择](src/filter16.py) · [训练权重记录](logs/integration.json)

手动提交时只选根目录的 `oj.zip`。V16 基于 V15-R，本地结果无法确认正式 OJ 是否超过 13.038。此前回传的 12.439 没有对应的 V15-R 压缩包摘要，不能将本地增量直接加到这个分数上。

## 同场配对测试

每套各 20 张图，120 个条件，每条件 16 局，每局 400 步。两版本使用相同起点、角色和队友随机流。五类厨房等权，公开图自协作、公开图陌生协作、新图自协作与新图陌生协作的权重分别为 2/7、3/7、1/7、1/7。表中差值由未舍入的分数计算。95% 区间来自 4,000 次地图内的配对重采样，仅覆盖固定地图和固定队友下的回合波动。这两套已用来诊断初版的递交策略，追加地图与追加队友单独列出。

| 本地队友 | 指标 | V15-R | V16 | 变化 | 变化的 95% 区间 |
|---|---|---:|---:|---:|---:|
{text}

[逐项统计](logs/summary.json) · [模仿学习明细](logs/src-fresh.json) · [混合明细](logs/src-mix.json)。模仿学习组中最低的陌生协作条件为 `{least[1]}`，搭档 `{least[2]}`，我方角色 {least[3]}，平均 {least[0]:.4f} 单。原始文件含初始种子与逐局订单。

## 陌生队友和新图专项

专项按回合等权，只比较同一行的两个版本。前 3 行是公开图上的策略梯度搭档，后 2 行是新地图搭档测试。每组都交换角色。追加队友与最后 40 张新图的 V16 结果在本版策略固定后首次评估。

| 对照组 | 配对局数 | 总交付 V15-R → V16 | 净增 | 每局差值 | 零交付局数 |
|---|---:|---:|---:|---:|---:|
{line('首组队友，7 张图',pg)}
{line('第二、三组，5 张图',rep)}
{line('追加两组，5 张图',out)}
{line('首批 40 张新图',h)}
{line('追加 40 张新图',k)}

第二、三组分开看，净变化分别为 {rep['by_trial'][0]:+}、{rep['by_trial'][1]:+} 单。追加两组分别为 {out['by_trial'][0]:+}、{out['by_trial'][1]:+} 单。不同队友的变化幅度差异较大。回放从首组队友中选取六局，另加一局追加组的短环堵塞，以及首批新图中订单变化最大的正反两例，便于排查行为。

[首组队友](build/validation/summary.json) · [第二、三组](build/validation/replications.json) · [追加队友](build/validation/external.json) · [首批新图](logs/hold.json) · [追加新图](logs/outside.json)

### 短环厨房的失分

短环厨房的两口锅只能从同一位置操作。在追加组第一位短环队友的第 8 局，我方扮演角色 0。队友拿着洋葱停在灶前，两锅都已煮熟，我方拿着盘子反复寻找入口。V15-R 交付了 11 单，V16 交付 0 单。可以在回放中选择“短环厨房 · 双锅堵塞”检查这一局，运行 `python -E -B build/inspect16.py 3` 可输出末段状态。

试过提前留出最后一个投料位及等待队友离开的方案。两轮 12 种设定中，一种让已测的五组短环策略梯度队友从 2,502 单增加到 2,574 单，但在另外 12 位队友的 576 局测试中从 7,107 单降至 7,029 单，故保留原候选策略。试验数据见[第二轮](build/ringsB.json)和[跨队友检查](build/ring_general.json)。

## 实现与取舍

- 只用当前回合的公开观察推断队友行为，先沿用 V15-R 的联合路线。偏离预期后，根据近期走位、面向、卡住时长、取盘与投料频率估计队友正在执行的任务。已知图的四个布局引入七组新权重，另对分区厨房调整补货时机。
- 在新图上按可达性和通道结构选择策略。开放图与单瓶颈图各有两个独立训练的模型，分别用模仿学习队友和混合队友训练。仅在两个模型选中同一替代动作，且各自比原动作高至少 2.6 个动作分值时覆盖。环形和多房间图保留 V15-R。双锅分区厨房在队友长时间没有换手且汤已备好时尝试腾出台面。
- 开发时还试了直接接管、以交互事件为决策点的训练以及隔墙递洋葱。递洋葱等改动在初版 40 图对照中净少 17 单，随后取消主动递洋葱。见[初版记录](build/ablation/logs/hold.json)与[筛选试验](build/selective.json)。筛选试验跳过了开局的联合计划，只用于比较候选方案。
- 本轮共 {len(full)} 个完整训练任务，合计 {steps:,} 个环境步，按训练日志统计，未计历史训练、试运行和评测。新增推理权重共 11 组。训练和推理动作核对共 {n_checks:,} 步，分歧 0 步。详见[任务模型](logs/equivalence.json)、[公开图](logs/memorycheck.json)和[地形模型](logs/routescheck.json)。
- [提交包校验](logs/verify.json)覆盖重置、单局与批量、奖励和交付计数。两套完整测试的耗时告警共 {warnings} 条。[Windows 单核抽检](logs/pinned-fresh.json)共 {timing['episodes']} 局，最慢一批 {timing['max_wall']['batch']:.3f} 秒，最长条件 {timing['max_wall']['condition']:.2f} 秒，峰值工作集 {timing['peak_working_set_mib']:.0f} MiB，告警 {timing['alerts']} 条。另在 [20 张新图](logs/cold16.json)分别冷启动，前 19 步最慢一批 {maxcold:.3f} 秒。硬件、调度和搭档不同会影响实际耗时。

"""
    tail=(D/'instructions16.md').read_text(encoding='utf8')
    (R/'README.md').write_bytes((content+tail+'\nOJ 包的 SHA-256 为 `'+sig+'`。\n').encode())
if __name__=='__main__':main()
