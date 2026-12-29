"""Compare unseen early-PPO partners. No parameters are updated using these trajectories."""
from b26 import *
from evidence26 import verify,provenance
from interlude26 import IDS,COUNT,LABEL,args
ROOT=W/'release'
def report():
    guard(4200)
    seal=verify(ROOT)
    frozen=read(ROOT/'freeze.json')
    assert frozen['manifest']==sha(ROOT/'manifest.json') and provenance()==frozen['provenance']
    assert sha(W/'site'/'submission.py')==frozen['loader']
    plan=read(ROOT/'earlyppo_plan.json')
    assert plan['policy']==frozen['manifest'] and sha(W/'interlude26.py')==plan['protocol']
    extra=read(ROOT/'earlyppo.json')
    assert extra['summary']['all']['count']==COUNT*2*len(IDS)
    sources={}
    actors={x['name']:x for x in extra['details']}
    groups=defaultdict(list)
    for v in IDS:
        h=args(v).steps
        n=f'mate{v}-{h}'
        p=W/'partners'/f'peer_9_{v}'
        d=read(p/'done.json')
        src=sha(p/f'net{h}.npz')
        assert d['checkpoints'][str(h)]==src
        for variant in ['base','tray5']:
            r=read(W/'studies'/LABEL/variant/f'9-{n}.json')
            assert r['actor']==src
        q=actors[n];groups[h].append((np.array(q['new'])-np.array(q['old'])).mean(0))
        sources[v]=dict(sha256=src,config=d['config'],cpu=d['cpu'])
    z=np.stack([np.stack(groups[h])for h in sorted(groups)])
    assert z.shape==(4,4,COUNT)
    rng=np.random.default_rng(19004203)
    col=rng.integers(COUNT,size=(20000,COUNT))
    draws=[]
    for a in z:
        ix=rng.integers(len(a),size=(20000,len(a)))
        x=np.take_along_axis(a[ix].mean(1),col,axis=1)
        draws.append(x.mean(1))
    left,right=np.round(np.quantile(np.mean(draws,0),[.025,.975]),4).tolist()
    horizons={h:round(float(np.mean(groups[h])),5)for h in sorted(groups)}
    row=extra['summary']['all']
    checks=dict(horizons=horizons,ci=[left,right],source=sources,positive=int((z.mean(2)>0).sum()),
                  unchanged=int((z.mean(2)==0).sum()),negative=int((z.mean(2)<0).sum()))
    save(ROOT/'earlyppo_checks.json',checks)
    sec=['','## 暖启后短期 PPO 补测','',
         f"另取 {len(IDS)} 个新训练的搭档，每个搭档采用模仿初始化再进行 8、16、32 或 48 轮 PPO，各训练进度 4 个搭档。每个搭档分别与两个角色配对，使用同一组 {COUNT} 个起点。总计 {row['count']} 局，V25 平均 {row['old_mean']:.3f}，冻结策略平均 {row['new_mean']:.3f}，差值 {row['delta']:+.3f}。角色 0 和 1 分别为 {row['sides'][0]:+.3f}、{row['sides'][1]:+.3f}。零单 {row['old_zeros']} → {row['new_zeros']}。各训练进度内重采样搭档，同时重采样共享起点，增量 95% 区间为 [{left:+.3f}, {right:+.3f}]。",'',
         '按 8、16、32、48 轮分组的平均差值依次为 '+'、'.join(f'{v:+.3f}'for v in horizons.values())+
         f"。{checks['positive']} 个搭档提升、{checks['unchanged']} 个相同、{checks['negative']} 个退步。该组单独记录在 earlyppo_plan.json、earlyppo.json、earlyppo_checks.json 中，保留此前的独立验证结果。"]
    readme=ROOT/'README.md'
    before=readme.read_text(encoding='utf8').split('\n## 暖启后短期 PPO 补测')[0]
    readme.write_text(before.rstrip()+'\n'+'\n'.join(sec)+'\n',encoding='utf8')
    print(*sec,sep='\n')
if __name__=='__main__':report()
