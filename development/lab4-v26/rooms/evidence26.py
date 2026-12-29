"""Write local development and validation evidence outside the agent payload."""
from b26 import *
from paired26 import paired
from blindplan26 import HOLD,HOLD_START,HOLD_N
from datetime import datetime,timezone
def verify(folder):
    snap=read(folder/'manifest.json')
    for n,v in snap['files'].items():
        assert v['sha256']==sha(folder/'agent'/n)==sha(W/'site'/n),n
    assert set(snap['files'])==set(f.name for f in (folder/'agent').iterdir())
    return snap
def provenance():
    peers={}
    for n in HOLD:
        p=(W/"freshpool"/(n+".npz"))if n.startswith("meteor_")else file(9,n)
        peers[n]=sha(p)
    extra={n:sha(W/n)for n in ("b26.py","blindplan26.py","meteor26.py","mates26.py","fire26.py","robust26.py","paired26.py")}
    old={p.name:sha(p)for p in (W/"studies"/"validation"/"base").glob("9-*.json")}
    return dict(actor_sources=peers,core_sources=extra,baseline_records=old)
def freeze(path,tag):
    folder=W/path
    snap=verify(folder)
    assert not any((W/'studies'/'validation'/tag).glob('*.json'))
    assert len(list((W/'studies'/'validation'/'base').glob('*.json')))==len(HOLD)
    out=folder/'freeze.json'
    cfg=dict(manifest=sha(folder/'manifest.json'),loader=sha(W/'site'/'submission.py'),
             protocol=sha(W/'blindplan26.py'),tag=tag,actors=list(HOLD),seeds=HOLD_N,seed_base=HOLD_START,
             provenance=provenance(),map=9,positions='Reverse player seats for each odd-indexed seed. Evaluate both agent roles.',
             created_utc=datetime.now(timezone.utc).isoformat())
    if out.exists():
        old=read(out);cfg['created_utc']=old['created_utc'];assert old==cfg
    else:save(out,cfg)
    print('frozen',sha(out),cfg['created_utc'],flush=True)
def summary(path,tag):
    folder=W/path
    meta=read(folder/'freeze.json')
    snap=verify(folder)
    assert meta['manifest']==sha(folder/'manifest.json')
    assert meta['loader']==sha(W/'site'/'submission.py')and meta['protocol']==sha(W/'blindplan26.py')
    assert tag==meta['tag'] and meta['provenance']==provenance()
    evidence={}
    for group in ('dev','teachers','rehearsal','validation'):
        base=W/'studies'/group/'base'
        scores=W/'studies'/group/tag
        x=set(f.name for f in base.glob('9-*.json'))
        y=set(f.name for f in scores.glob('9-*.json'))
        if not y and group=='rehearsal':continue
        assert x==y,(group,x-y,y-x)
        output=folder/(group+'.json')
        report=paired(group,tag,output)
        if group=='validation':assert report['all']['count']==2*HOLD_N*len(HOLD)
        evidence[group]=report
    parity={}
    for n in ('abacus_900','tonic_1500','basil_1100'):
        f=W/'logs'/('parity_'+n+'.json')
        if f.exists():parity[n]=read(f)
    previous=read(W/'checks'/'self_base.json')
    current=read(W/'checks'/('self_'+path+'.json'))
    assert previous['actions']==current['actions'] and previous['points']==current['points']
    exact=read(folder/'exact.json')
    assert 'delivery'in exact and 'bc_opal'in exact
    latency=read(folder/'timing.json')
    assert max(row['max_wall']for row in latency['rows'])<5.
    summary=dict(freeze_sha=sha(folder/'freeze.json'),source_files=snap['files'],summary=evidence,
       definition=dict(role='paired by role and seed',ci_seed='resample within-actor paired seed indices',
                       ci_shared_seed='resample the same start index across all actors together',
                       ci_coach='cluster by actor, merging warm and trained snapshots of a shared actor',
                       old_cpu='seconds for simulator, both players and serialization',new_agent_batch='mean wall seconds per act_batch'),
       selfplay=dict(previous=previous,candidate=current),parity=parity,packed_exact=exact,timing=latency)
    save(folder/'summary.json',summary)
    train={}
    for key in ['dock','clove','basil','granary','basilica','abacus','tonic']:
        d=read(W/'act'/key/'done.json')
        train[key]={k:d[k]for k in ('config','steps','elapsed','cpu','source')if k in d}
    tables={}
    for key in ['joint','bring']:
        d=read(W/'act'/'deli'/(key+'.json'))
        tables[key]=d
    save(folder/'fit.json',dict(neural=train,table=tables,fit_sources={
        p:sha(W/p)for p in ('fitgate26.py','hearth26.py','fitpan26.py','bistrogen26.py','deli26.py',
                            'history26.py','pulse26.py','bcfit26.py','forecast26.py','pack26.py',
                            'self26.py','verify26.py','latency26.py','paired26.py','blindplan26.py')}))
    code=chr(96)*3
    lines=['# 公开多房间协作模块','',
           '只复制 agent 下的文件到 V25 解压目录，替换 submission.py 内 Episode.act 的地图 9 分支，保留其余派发逻辑。','',
           code+'python',snap['hook'],code,'',
           '状态仅取自同一局的可见位置、朝向、持物、锅进度和柜台物品。前 76 步比较几类本地自训策略对已发生动作的解释力度，匹配后按三步交通预测和当前分工选择任务。对路线稳定的伙伴，直接查询离线双人规划表。自协作仍沿用原来的共同计划。','',
           '|配对组|局数|V25|候选|差值|角色 0|角色 1|零单局变化|','|---|---:|---:|---:|---:|---:|---:|---:|']
    names={'joint':'联训后','warm-start':'暖启','joint+warm':'联训及暖启合并','raw':'其他专业分工','other-ppo':'其他策略梯度','imitation':'模仿学习','rule':'公开规则','all':'合计'}
    for key,label in [('dev','开发'),('teachers','规则扩展'),('rehearsal','额外开发'),('validation','独立验证')]:
        if key not in evidence:continue
        rows=evidence[key]
        for kind,x in rows.items():
            if key!='validation'and kind!='all':continue
            a,b=x['sides']
            lines.append(f"|{label} {names.get(kind,kind)}|{x['count']}|{x['old_mean']:.3f}|{x['new_mean']:.3f}|{x['delta']:+.3f}|{a:+.3f}|{b:+.3f}|{x['old_zeros']} → {x['new_zeros']}|")
    x=evidence['validation']['all'];timer=latency['rows']
    lines+=['','独立验证采用 6 对同源暖启和联训快照、8 个新训练的策略梯度队友、6 个新训练的模仿学习队友及 3 种公开规则。每个队友评测两角色各 12 个相同起点。合计行按局数平均，联训及暖启合并行仅用于补充说明。公开规则复用公开算法和独立随机流。','',
           f"独立验证按队友聚类抽样的 95% 区间为 {x['ci_coach']}，按共享起点抽样为 {x['ci_shared_seed']}。覆盖范围仅限于本地图和本地样本，无法推出正式榜单的搭档组合或综合成绩。",'',
           f"48 局自协作双方动作和交付数均与 V25 一致，均值 {current['mean']:.3f}。独立验证的单批平均 {x['new_agent_batch']*1000:.2f} 毫秒，峰值 {x['peak']:.3f} 秒。32 局混合压力测试共 800 批，峰值 {max(q['max_wall']for q in timer):.3f} 秒。以上耗时随机器负载变化。",'',
           '额外文件均为 Python 源码或纯数值 NPZ。离线训练和规划使用 C++，正式推理仅依赖标准库、NumPy 及 V25 自带模块。连续占据取料点、餐盘点或唯一通道的搭档仍可能造成长期阻塞。']
    (folder/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':
    guard(4200)
    (freeze if sys.argv[1]=='freeze'else summary)(*sys.argv[2:])

