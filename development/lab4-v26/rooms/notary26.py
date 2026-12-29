"""Supplementary evidence. Recheck frozen policy hashes and supplementary actor identity."""
from b26 import *
from evidence26 import verify,provenance
from spring26 import IDS,COUNT,LABEL
ROOT=W/'release'
def validate():
    guard(4200)
    seal=verify(ROOT)
    frozen=read(ROOT/'freeze.json')
    assert frozen['manifest']==sha(ROOT/'manifest.json') and provenance()==frozen['provenance']
    assert sha(W/'site'/'submission.py')==frozen['loader']
    initial=read(ROOT/'warmcheck_plan.json')
    assert initial['policy']==frozen['manifest'] and sha(W/'spring26.py')==initial['protocol']
    timing=[]
    for name in ['timing_reference','timing']:
        v=read(ROOT/(name+'.json'))
        assert all(q['n']==32 and q['calls']==400 and not q['over5']for q in v['rows'])
        timing.append(dict(mean_ms=round(float(np.mean([q['mean_wall']for q in v['rows']]))*1000,4),
               mean_cpu_ms=round(float(np.mean([q['mean_cpu']for q in v['rows']]))*1000,4),
               peak_ms=round(max(q['max_wall']for q in v['rows'])*1000,4)))
    flow=read(ROOT/'flow.json')['groups']['joint+warm']
    robust=read(ROOT/'validation_uncertainty.json')
    validation=read(ROOT/'validation.json')['summary']['all']
    extra=read(ROOT/'warmcheck.json')
    assert extra['summary']['all']['count']==COUNT*2*len(IDS)
    sources={}
    for v in IDS:
        p=W/'partners'/f'peer_9_{v}'
        d=read(p/'done.json')
        src=sha(p/'net0.npz')
        assert d['checkpoints']['0']==src
        for variant in ['base','tray5']:
            r=read(W/'studies'/LABEL/variant/f'9-mate{v}-0.json')
            assert r['actor']==src
        sources[v]=dict(sha256=src,config=d['config'],cpu=d['cpu'])
    z=np.stack([(np.array(q['new'])-np.array(q['old'])).mean(0)for q in extra['details']])
    rng=np.random.default_rng(5122026)
    assert z.shape==(len(IDS),COUNT)
    ix=rng.integers(len(IDS),size=(20000,len(IDS)))
    j=rng.integers(COUNT,size=(20000,COUNT))
    observed=np.take_along_axis(z[ix].mean(1),j,axis=1).mean(1)
    lo,hi=np.round(np.quantile(observed,[.025,.975]),4).tolist()
    row=extra['summary']['all']
    meta=read(ROOT/'fit.json')
    total=sum(v['cpu']for v in meta['neural'].values())
    steps=sum(v['steps']for v in meta['neural'].values())
    ttab=sum(v['elapsed']for v in meta['table'].values())
    p=read(ROOT/'exact.json')
    steps_checked=sum(v['steps']for v in p.values()if isinstance(v,dict))
    assert steps_checked==44800 and p['reset_singletons']==8
    evidence=dict(archive_bytes=seal['archive_bytes'],array_bytes=seal['numpy_bytes'],fit_seconds=total,fit_steps=steps,
            table_seconds=ttab,source=sources,baseline32=timing[0],candidate32=timing[1],
            warmcheck_ci=[lo,hi],positive=int((z.mean(1)>0).sum()),negative=int((z.mean(1)<0).sum()))
    save(ROOT/'checks.json',evidence)
    V=robust['ci95']['all']
    def item(k):
        x,y,_=flow['metrics'][k]
        return f'{x:.2f} → {y:.2f}'
    text=['','## 独立检验与补充压力测试','',
          f"独立验证中新增 {validation['new']-validation['old']} 单，{validation['wins']} 局提升、{validation['loss']} 局下降、{validation['count']-validation['wins']-validation['loss']} 局相同。共 {robust['positive_actors']} 个搭档提升，{robust['negative_actors']} 个退步。对训练搭档、共享起点同时重采样 20,000 次，保留同源快照和双方角色配对，固定公开规则，增量 95% 区间为 [{V['low']:+.3f}, {V['high']:+.3f}]。",'',
          f"首次验证暖启单项的不确定性较高，因此又训练了 {len(IDS)} 个新搭档，仅保留模仿阶段结束时的快照。每个搭档的两个角色各 {COUNT} 局。模型和分流阈值保持冻结，补测分开列示。总计 {row['count']} 局，V25 平均 {row['old_mean']:.3f}，本次平均 {row['new_mean']:.3f}，差值 {row['delta']:+.3f}，按队友和起点同时重采样的 95% 区间 [{lo:+.3f}, {hi:+.3f}]。角色 0 和 1 分别 {row['sides'][0]:+.3f}、{row['sides'][1]:+.3f}。零单 {row['old_zeros']} → {row['new_zeros']}。",'',
          f"开发轨迹的 {flow['episodes']} 局联训与暖启对照中，出现移动冲突的平均步数 {item('collision')}，首单步数 {item('first_order')}，由搭档亲手交付的订单数 {item('partner_served')}。零单局的首单步数按 401 计。",'',
          f"32 路混合批次的行动平均耗时 {timing[0]['mean_ms']:.2f} → {timing[1]['mean_ms']:.2f} 毫秒。独立验证全套 CPU 时间 {validation['old_cpu']:.2f} → {validation['new_cpu']:.2f} 秒，包含双方策略和模拟器。打包后对比 {steps_checked:,} 步轨迹与 8 次单局重置，共 {steps_checked+3200:,} 步动作完全一致。",'',
          f"离线训练主线包含 7 个训练阶段，共 {steps:,} 环境步，累计 CPU 时间 {total:.1f} 秒。两张离线规划表生成用时合计 {ttab:.1f} 秒。这里只统计主线网络和表格生成，其他消融、队友构造及筛选成本另计。",'',
          '复核时可查阅 freeze.json 与 manifest.json 中的策略和队友摘要，validation.json 的逐局结果，validation_uncertainty.json 的重采样统计，warmcheck_plan.json 和 warmcheck.json 的补测记录，flow.json 的开发轨迹，以及 checks.json 和 fit.json 的训练与耗时信息。以上均留在本地，提交只需 agent 目录内的文件及前述挂接。']
    readme=ROOT/'README.md'
    source=readme.read_text(encoding='utf8').split('\n## 独立检验与补充压力测试')[0]
    readme.write_text(source.rstrip()+'\n'+'\n'.join(text)+'\n',encoding='utf8')
    print(*text[:10],sep='\n')
if __name__=='__main__':validate()
