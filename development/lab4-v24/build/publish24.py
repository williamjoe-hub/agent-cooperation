"""Aggregate the five frozen validation suites, verify independent arithmetic, and render the release notes."""
from auditfinal24 import *
from collections import Counter
import statistics
pretty={'flight':'两种规则与微调队友','mirror':'以学习型队友为主','dawn':'规则与从零训练队友','learn':'模仿学习队友','mixed':'规则与模仿混合'}
families={'open':'开阔','ring':'环形','bottleneck':'瓶颈','handoff':'隔断传递','multiroom':'多房间'}
def calc(raw):
    # Independent computation. Give equal mass to each family before combining the four blocks.
    stats={}
    for split,side in (('public','own'),('public','cross'),('new','own'),('new','cross')):
        pieces={}
        for family in FAMILIES:
            rows=[row for row in raw['rows'] if row['split']==split and row['family']==family and (row['role']==-1)==(side=='own')]
            pieces[family]=statistics.mean(statistics.mean(row['orders'])for row in rows)
        stats[split+'_'+side]=statistics.mean(pieces.values())
    stats['new']=(stats['new_own']+stats['new_cross'])/2
    stats['overall']=(stats['public_own']*2+stats['public_cross']*3+stats['new']*2)/7
    return stats
def audit_single(name):
    report=read(R/'logs'/f'comparison-src-{name}.json')
    assert report['archive']==FINAL and report['baseline']==ANCHOR
    a,b=[read(R/'logs'/f'{tag}-{name}.json') for tag in ('base','src')]
    for z,signature,prefix in [(a,ANCHOR,'base'),(b,FINAL,'candidate')]:
        assert z['archive']==signature
        assert len(z['rows'])==120 and len(z['maps'])==20
        assert all(len(u['orders'])==16 and all(type(x)==int and 0<=x<=400 for x in u['orders'])for u in z['rows'])
        assert len(z['panels'])==20 and z['panels']==a['panels']
        computed=calc(z)
        assert abs(computed['overall']-report['b'][prefix])<1.e-10
        for block in ['public','new']:
            for field in ['own','cross']:
                assert abs(computed[block+'_'+field]-report[block][field][prefix])<1.e-10
    for p,q in zip(a['rows'],b['rows'],strict=True):
        assert all(p[x]==q[x]for x in ('map','role','partner','seeds0','seeds1','family','split'))
    assert sum(sum(b['orders'])-sum(a['orders'])for a,b in zip(a['rows'],b['rows']))==report['b']['net']
    return report
def partner_breakdown():
    from collections import defaultdict
    cells=defaultdict(list)
    for name in SUITES:
        base=read(R/'logs'/f'base-{name}.json')['rows']
        release=read(R/'logs'/f'src-{name}.json')['rows']
        for a,b in zip(base,release,strict=True):
            if a['role']==-1:continue
            n=a['partner']
            assert n==b['partner']
            if n in ('balanced','patient','delivery'):kind='rule'
            elif n in ('plum','orchid','tulip'):kind='imitation'
            elif n.startswith('pg24_'):kind='adjusted'
            elif n in ('wide-5-200','terrain-5-144'):kind='scratch'
            else:raise ValueError(n)
            pairs=list(zip(a['orders'],b['orders'],strict=True))
            cells[a['split'],kind].extend(pairs)
            if kind!='rule':cells[a['split'],'learned'].extend(pairs)
    out={}
    for split,size in [('public',4800),('new',3200)]:
        group={}
        for kind in ('learned','imitation','adjusted','scratch','rule'):
            p=cells[split,kind]
            a,b=zip(*p)
            group[kind]=dict(n=len(a),base=statistics.mean(a),candidate=statistics.mean(b),
                             delta=(sum(b)-sum(a))/len(a),net=sum(b)-sum(a),zeros=[a.count(0),b.count(0)])
        assert group['learned']['n']+group['rule']['n']==size
        for k in ('n','net'):
            assert group['learned'][k]==sum(group[t][k] for t in ('imitation','adjusted','scratch'))
        out[split]=group
    return out
def summary():
    reports=[audit_single(t)for t in SUITES]
    seeds=set();grids=set()
    for name in SUITES:
        z=read(R/'logs'/f'src-{name}.json')
        for m in z['maps']:
            if m['split']=='new':grids.add(tuple(m['grid']))
        for r in z['rows']:seeds.add(tuple(r['seeds0']))
    def short(r):return {k:r[k] for k in ['base','candidate','delta','ci','wins','losses','ties','zeros','net','n']}
    def combine(rows):
        rows=list(rows)
        result={k:statistics.mean(r[k]for r in rows)for k in ('base','candidate','delta')}
        result.update({key:sum(r[key]for r in rows)for key in ('wins','losses','ties','net','n')})
        result['zeros']=[sum(r['zeros'][i]for r in rows)for i in range(2)]
        return result
    def blocks(r):return dict(overall=r['b'],self=r['public']['own'],cross=r['public']['cross'],transfer=r['new']['combined'],new_self=r['new']['own'],new_cross=r['new']['cross'])
    rows=[blocks(q)for q in reports]
    total={k:combine(r[k]for r in rows)for k in rows[0]}
    assert total['overall']['n']==9600
    fam={f:{subset:combine(r[subset]['families'][f]['cross']for r in reports) for subset in ('public','new')}for f in FAMILIES}
    maps={m['id']:combine(r['public']['maps'][m['id']]['cross']for r in reports)for m in public()}
    terrain={m:dict(suite=n,own=short(x['own']),cross=short(x['cross']),combined=short(x['combined']))
             for n,r in zip(SUITES,reports) for m,x in r['new']['maps'].items()}
    assert len(terrain)==len(grids)==50
    for key,metric in [('own','new_self'),('cross','new_cross'),('combined','transfer')]:
        for part in ('base','candidate','delta'):
            assert abs(statistics.mean(board[key][part] for board in terrain.values())-total[metric][part])<1.e-9
    isolated=read(R/'logs/isolated.json')
    assert isolated['archive']==FINAL
    actual=isolated['samples']
    for q in actual.values():
        origin=read(R/'logs'/f"src-{q['suite']}.json")
        cells=[c for c in origin['rows']if c['map']==q['map']]
        row=cells[q['row_index']]
        assert row['orders']==q['orders'] and q['orders_verified']
        assert hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()==q['source_sha256']
    timing=dict(samples=len(actual),max_RSS=max(r['peak_working_set_mib']for r in actual.values()),max_page=max(r['peak_pagefile_mib']for r in actual.values()),
                wall={k:max(r['wall'][k]for r in actual.values()) for k in ('load','batch','condition')},
                cpu={k:max(r['cpu'][k]for r in actual.values())for k in ('load','batch','condition')},
                alerts=[k for k,q in actual.items() if q['alerts']])
    info=dict(archive=FINAL,anchor=ANCHOR,user_report=read(R/'logs/anchor.json')['oj'],n_new=len(grids),source_count=len(seeds),
              suites={s:dict(name=pretty[s],**{k:short(v)for k,v in row.items()},timing=r['timing'])for s,row,r in zip(SUITES,rows,reports)},
              aggregate=total,families=fam,public_maps=maps,new_maps=terrain,isolated=timing,by_partner_unweighted=partner_breakdown())
    save(R/'logs/final-summary.json',info)
    return info
def md(info):
    suites=info['suites'];avg=info['aggregate'];b=avg['overall']
    fmt=lambda s:f"{s:+.4f}"
    def reportrow(d):
        return f"{d['base']:.4f} | {d['candidate']:.4f} | {d['delta']:+.4f}"
    groups='\n'.join(f"| {q['name']} · {s} | {reportrow(q['overall'])} | {q['overall']['ci'][0]:+.4f} 至 {q['overall']['ci'][1]:+.4f} | {q['cross']['delta']:+.4f} | {q['transfer']['delta']:+.4f} |" for s,q in suites.items())
    labels={'overall':'综合','self':'公开图自协作','cross':'公开图陌生队友','transfer':'新图合计','new_self':'新图自协作','new_cross':'新图陌生队友'}
    values='\n'.join(f"| {labels[k]} | {reportrow(d)} | {d['n']:,} | {d['net']:+,} |" for k,d in avg.items())
    bytype='\n'.join(f"| {families[k]} | {reportrow(d['public'])} | {reportrow(d['new'])} |" for k,d in info['families'].items())
    bymap='\n'.join(f"| {k} | {reportrow(d)} | {d['zeros'][0]} → {d['zeros'][1]} |" for k,d in info['public_maps'].items())
    keynames={'learned':'**学习型合计**','imitation':'模仿学习','adjusted':'策略梯度微调','scratch':'从零训练的 PPO','rule':'规则队友'}
    actors=info['by_partner_unweighted']
    byactor='\n'.join(f"| {label} | {actors['public'][kind]['n']:,} | {reportrow(actors['public'][kind])} | {actors['new'][kind]['n']:,} | {reportrow(actors['new'][kind])} |" for kind,label in keynames.items())
    speed=info['isolated'];a=speed['wall']
    peak=max(r['timing']['max_batch_seconds']for r in suites.values())
    warnings=sum(len(r['timing']['warnings'])for r in suites.values())
    worst=min(info['public_maps'],key=lambda m:info['public_maps'][m]['delta'])
    best=max(info['public_maps'],key=lambda m:info['public_maps'][m]['delta'])
    terrain=info['new_maps']
    def change(key):
        diffs=[q[key]['delta'] for q in terrain.values()]
        w=sum(x>1.e-9 for x in diffs);l=sum(x< -1.e-9 for x in diffs)
        return f'{w} 张提高，{len(diffs)-w-l} 张持平，{l} 张下降'
    newlow=min(terrain,key=lambda q:terrain[q]['combined']['delta'])
    newhigh=max(terrain,key=lambda q:terrain[q]['combined']['delta'])
    summary=f"""# Lab 4 协作厨房 · V24-R

**提交文件为 [oj.zip](oj.zip)**。文件已冻结。由你自行提交，尚无 V24-R 的正式 OJ 分数。

| 文件 | 用途 | SHA-256 |
|---|---|---|
| [oj.zip](oj.zip) | V24-R 候选 | {FINAL} |
| [base/oj.zip](base/oj.zip) | V22-S 回退包 | {ANCHOR} |

你回传的 V22-S 正式成绩为 **12.501**，区间 12.475 至 12.525，自协作 14.988，陌生队友协作 11.320，新图迁移 11.785。V24-R 从这份原包构建。以下都是本地配对结果，不能将本地增量直接加到 OJ 分数上，也无法由此确认达到 13.038。

## 冻结后的五组验证

每组使用相同的 10 张公开图，另配 10 张按组生成的新图，各 120 个条件。每个条件跑 16 局，每局 400 步。两版共享该条件的角色、队友、出生点和随机种子。五组共 {b['n']:,} 对回合，覆盖 {info['n_new']} 张不同的新图。先在每项内对五类地图等权，再按公开图自协作、公开图陌生队友、新图合计 2∶3∶2 计分。新图的自协作和陌生队友各占一半。最后对五组本地综合分等权取平均。

| 指标 | V22-S | V24-R | 差值 | 对局 | 净增订单 |
|---|---:|---:|---:|---:|---:|
{values}

两版逐局比较，V24-R 有 {b['wins']:,} 局提升，{b['ties']:,} 局持平，{b['losses']:,} 局下降。零单局从 {b['zeros'][0]} 变为 {b['zeros'][1]}。净增订单直接相加，未按地图权重折算。

| 本地队友组合 | V22-S | V24-R | 综合差 | 差值的 95% 区间 | 公开图陌生队友差 | 新图合计差 |
|---|---:|---:|---:|---:|---:|---:|
{groups}

区间在每张固定地图内同步重抽两版的 16 个起点，重复 4,000 次。它反映固定队友与地图上的起点波动，不含更换队友策略或地图集合的影响。这些开发队友均来自本地，未使用正式 OJ 的隐藏队友和地图。部分隔断场景用模仿学习搭档补齐，实际队友清单保存在各组日志。

## 学习型队友

以下按队友实际训练方法分组，逐局等权统计，均为 V22-S 与 V24-R 在同一批起点上的对照。学习型合计包含其下三行。各类型分配到的地图比例不同，这张表用于比较同一类型下的版本差异，综合成绩仍按上表的地图类别权重计算。

| 陌生队友 | 公开图对局 | V22-S | V24-R | 差值 | 新图对局 | V22-S | V24-R | 差值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{byactor}

## 各地图与陌生队友的协作

公开图中，提升最大的是 {best}（{fmt(info['public_maps'][best]['delta'])}），最低的是 {worst}（{fmt(info['public_maps'][worst]['delta'])}）。下表的两侧都只统计与陌生队友的合作。

| 地图类别 | 公开图 V22-S | 公开图 V24-R | 差值 | 新图 V22-S | 新图 V24-R | 差值 |
|---|---:|---:|---:|---:|---:|---:|
{bytype}

| 公开地图 | V22-S | V24-R | 差值 | 零单局 |
|---|---:|---:|---:|---:|
{bymap}

## 新图上的稳定性

将单张新图的自协作和陌生队友成绩等权合并，50 张新图中有 {change('combined')}。只看陌生队友时，{change('cross')}。在本次抽到的地图中，综合增幅最大的是 {newhigh}（{fmt(terrain[newhigh]['combined']['delta'])}），降幅最大的是 {newlow}（{fmt(terrain[newlow]['combined']['delta'])}）。每张新图只对应一组本地队友，单图结果同时受队友组成影响。

## 本轮采用的改动

- 三张公开环形图使用可变时长 PPO 网络。模型从本局可观测的动作和任务进度选择工作，遇到阻塞、手持物变化或任务失效时重新选择。训练阶段采用本地搭档，提交包仅使用 Python 与 NumPy 推理。
- 多房间图保留经过消融的任务选择表和原解堵策略。隔断图补充供料、取盘与交付决策。新图使用交通预测和柜台转交，检测到搭档与协作计划分离后切换到响应策略。
- 自协作采用经模拟器验证的公开图交接路线，以及新图的双人调度。保留原计划作为回退。
- 训练和选型阶段的统计单列于 [development.json](logs/development.json)。例如 known-ring 的一批示范起步搭档中，208 局总单量从 1,169 增至 1,448，零单局也从 6 增至 9。这批开发数据未计入上方五组冻结评测。

## 文件与运行核验

提交包含 151 个文件，压缩后 80,063,594 字节，解压后 161,931,282 字节。入口位于 ZIP 根目录。完整性检查见 [archive-check.json](logs/archive-check.json)。

五组本地并发评测记录的单批耗时最高为 {peak:.3f} 秒，时限提示 {warnings} 项。另将推理端固定在单个逻辑 CPU 上，对 {speed['samples']} 个条件从 ZIP 冷启动。抽检订单逐局与日志一致。抽检最大加载时间 {a['load']:.3f} 秒，最大单批 {a['batch']:.3f} 秒，单条件推理最高 {a['condition']:.3f} 秒。峰值工作集 {speed['max_RSS']:.1f} MiB，单核抽检提示 {len(speed['alerts'])} 项。机器、后台负载和正式评测环境会影响耗时。

[验证汇总](logs/final-summary.json) · [独立进程抽检](logs/isolated.json) · [评测明细](logs/) · [复现步骤](REPRODUCE.md)
"""
    (R/'README.md').write_text(summary,encoding='utf8',newline='\n')
if __name__=='__main__':
    info=summary();md(info)
    for k,r in info['aggregate'].items():print(k,r)

