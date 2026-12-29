"""Read and pair the two frozen sides of Harbor. No simulator calls."""
from lab25 import *
from tournament25 import draw
def get(which):
    sig=ANCHOR if which=='base'else sha(R/'oj.zip')
    slots=[p for p in (D/'matches').glob('*/suite.json')if read(p)['archive']==sig and read(p)['name']=='harbor']
    assert len(slots)==1
    src=slots[0];f=read(src)
    assert f['code']['tournament25.py']==sha(D/'tournament25.py')
    row={}
    for j in range(20):
        p=src.parent/f'board{j:02d}.json'
        if not p.exists():continue
        a=read(p);assert a['id']==j and a['ref']==sha(src) and a['archive']==sig
        ref=draw(f,j)
        assert len(ref)==len(a['rows'])==(7 if j<10 else 5)
        for q,b in zip(ref,a['rows']):
            assert all(q[k]==b[k]for k in q) and len(b['orders'])==16
            assert np.mean(b['orders'])==b['mean'] and all(isinstance(n,int)and n>=0 for n in b['orders'])
        row[j]=a
    return f,row
def finish():
    a,left=get('base');b,right=get('src')
    assert all(v==b[k]for k,v in a.items()if k!='archive')
    ref=read(R/'logs/harbor-locked.json')
    assert all(v==a[k]for k,v in ref.items())
    detail=[]
    categories=Counter((m['split'],m['family'])for m in a['maps'])
    for j in sorted(left.keys()&right.keys()):
        s=a['maps'][j];sec=s['split'];fam=s['family']
        nr=categories[sec,fam]
        for x,y in zip(left[j]['rows'],right[j]['rows']):
            role=x['role'];own=role==-1;pub=sec=='public';name=x['partner']
            part=('public_self' if own else 'public_cross')if pub else('new_self'if own else'new_cross')
            weight=((2 if own else .5)if pub else(1 if own else .25))/(35*nr)
            profile='own' if own else 'learned' if name.startswith('live')else 'rule'
            detail.append((j,part,weight,x['orders'],y['orders'],fam,profile,role))
    print('progress',len(left),len(right),'conditions',len(detail),'of 120')
    for which,records in [('base',left),('src',right)]:
        v=sum((p['rows'] for p in records.values()),[])
        if not v:continue
        print(which,sorted(records),round(max(q['max_batch_seconds']for q in v),3),'cpu_peak',round(max(q['max_cpu']for q in v),3))
    if len(detail)<120:
        for j in sorted(left.keys()&right.keys())[-3:]:
            d=[y for y in detail if y[0]==j];delta=np.array([u[4]for u in d])-np.array([u[3]for u in d])
            print(j,'own',round(float(delta[0].mean()),3),'cross',round(float(delta[1:].mean()),3))
        return
    assert sha(R/'oj.zip')==b['archive']==read(R/'logs/harbor-package.json')['archive']
    assert sha(B/'oj.zip')==ANCHOR
    assert len({(v[0],v[1],k)for k,v in enumerate(detail)})==120
    w=np.asarray([v[2]for v in detail]);assert abs(w.sum()-1)<1e-10
    part=np.array([v[1]for v in detail]);family=np.array([v[5]for v in detail])
    typ=np.array([v[6]for v in detail]);role=np.array([v[7]for v in detail])
    ids=np.array([v[0]for v in detail])
    base,cand=(np.array([v[j]for v in detail])for j in [3,4])
    assert cand.shape==base.shape==(120,16)
    diff=cand-base
    rng=np.random.default_rng(165202612)
    draws=rng.integers(16,size=(20,10000,16),dtype=np.int16)
    def result(mask):
        mass=w[mask];mass=mass/mass.sum()
        old=float(np.average(base[mask].mean(1),weights=mass))
        new=float(np.average(cand[mask].mean(1),weights=mass))
        change=diff[mask]
        boot=np.zeros(10000)
        for k in np.unique(ids[mask]):
            a1=ids[mask]==k
            pooled=mass[a1]@change[a1]
            boot+=pooled[draws[k]].mean(1)
        return dict(base=old,entry=new,delta=new-old,limits=np.quantile(boot,[.025,.975]).tolist(),
                    n=change.size,wins=int((change>0).sum()),losses=int((change<0).sum()),ties=int((change==0).sum()),
                    zero=[int((a1[mask]==0).sum())for a1 in (base,cand)])
    val={'all':result(ids>=0)}
    for key in ['public_self','public_cross','new_self','new_cross']:val[key]=result(part==key)
    val['transfer']=result(ids>=10)
    for j,k in enumerate(['public_cross','new_cross']):
        for name in ('rule','learned'):
            val[k+'_'+name]=result((part==k)&(typ==name))
        for r in [0,1]:val[f'{k}_role{r}']=result((part==k)&(role==r))
    for key in ('base','entry'):
        estimate=(val['public_self'][key]*2+val['public_cross'][key]*3+val['transfer'][key]*2)/7
        assert abs(estimate-val['all'][key])<1e-9
        assert abs((val['new_self'][key]+val['new_cross'][key])/2-val['transfer'][key])<1e-9
    def clock(records):
        rows=sum([records[j]['rows']for j in range(20)],[])
        peaks={q:max(r[q]for r in rows)for q in ('init_seconds','act_seconds','max_batch_seconds','max_cpu','cpu')}
        peaks.update(total_cpu=sum(r['cpu']for r in rows),total_wall=sum(r['act_seconds']for r in rows),warn=[dict(map=r['map'],role=r['role'],partner=r['partner'],peak=r['max_batch_seconds'],cpu_peak=r['max_cpu'],wall=r['act_seconds']) for r in rows if r['max_batch_seconds']>5 or r['init_seconds']>30 or r['act_seconds']>120])
        return peaks
    families={s:{q:result((family==s)&(part==q))for q in ('public_self','public_cross','new_self','new_cross')}for s in FAMILIES}
    boards=[dict(map=s['id'],family=s['family'],split=s['split'],own=result((ids==j)&(role<0)),cross=result((ids==j)&(role>=0)),learned=result((ids==j)&(typ=='learned')),rule=result((ids==j)&(typ=='rule')))for j,s in enumerate(a['maps'])]
    final=dict(base_hash=ANCHOR,entry_hash=b['archive'],design=sha(R/'logs/harbor-locked.json'),program=sha(__file__),score=val,families=families,boards=boards,clock=dict(base=clock(left),entry=clock(right)))
    for label,records,spec in [('base',left,a),('src',right,b)]:
        path=R/'logs'/f'{label}-harbor.json'
        if path.exists():
            stored=read(path)
            assert stored['archive']==spec['archive']and stored['rows']==sum([records[j]['rows']for j in range(20)],[])
        else:save(path,dict(**spec,rows=sum((records[j]['rows']for j in range(20)),[]),seconds=[records[j]['elapsed']for j in range(20)]))
    save(R/'logs/harbor-result.json',final)
    print('total',val['all'])
    for k in list(val)[1:]:print(k,*[round(val[k][q],5)for q in ('base','entry','delta')])
    print('timing',final['clock']['entry'])
    summary(final)
def summary(report):
    v=report['score'];a=v['all'];c=report['clock']['entry']
    lines=['# V25 Harbor 本地对照结果','',
        f"本地综合平均订单从 **{a['base']:.4f}** 变为 **{a['entry']:.4f}**，变化 **{a['delta']:+.4f}**。每版跑完 120 个条件，每个条件 16 局，共 1,920 局。两版的地图、队友、角色和随机序列相同。",'',
        '用户回传的最近一次正式 OJ 为 12.560，按上一版 V24-R 记录。V25 未提交，正式分数未知。Harbor 与 OJ 的地图、队友和随机序列不同，不能把本地变化直接加到正式成绩上。','',
        '## 加权结果','','| 项目 | V24-R | V25 | 变化 |','|---|---:|---:|---:|']
    labels={'all':'综合','public_self':'已知图自协作','public_cross':'已知图陌生队友','transfer':'新图迁移','new_self':'新图自协作','new_cross':'新图陌生队友','public_cross_rule':'已知图规则队友','public_cross_learned':'已知图学习队友','new_cross_rule':'新图规则队友','new_cross_learned':'新图学习队友'}
    for k,lab in labels.items():
        x=v[k];lines.append(f"| {lab} | {x['base']:.4f} | {x['entry']:.4f} | {x['delta']:+.4f} |")
    lines+=['','综合按已知图自协作 2/7、已知图陌生协作 3/7、新图迁移 2/7 加权。新图迁移中自协作与陌生协作各占一半。五种地图类别等权，同类内地图等权，陌生队友和双方角色分别等权。','',
        f"按相同开局逐局比较，V25 多完成订单的有 {a['wins']} 局，持平 {a['ties']} 局，减少 {a['losses']} 局。零单局从 {a['zero'][0]} 变为 {a['zero'][1]}。这些局数未经加权。",'',
        '## 分地图类别的变化','','| 类别 | 已知图自协作 | 已知图陌生队友 | 新图自协作 | 新图陌生队友 |','|---|---:|---:|---:|---:|']
    for key,lab in zip(FAMILIES,('开阔','环形','瓶颈','隔断交接','多房间')):
        lines.append('| '+lab+' | '+' | '.join(f"{report['families'][key][k]['delta']:+.4f}" for k in ['public_self','public_cross','new_self','new_cross'])+' |')
    lines+=['','## 逐图结果','','| 地图 | 自协作原版 | 自协作 V25 | 陌生原版 | 陌生 V25 | 陌生差值 |','|---|---:|---:|---:|---:|---:|']
    for r in report['boards']:
        own=r['own'];other=r['cross']
        lines.append(f"| {r['map']} | {own['base']:.3f} | {own['entry']:.3f} | {other['base']:.3f} | {other['entry']:.3f} | {other['delta']:+.3f} |")
    lines+=['','## 测试范围','',
        '使用课程提供的 JAX 模拟器和规则策略。Harbor 包含 10 张已知图和 10 张独立生成图。已知图每图配两个规则队友和一个独立训练的学习队友，新图每图配一个规则队友和一个独立训练的学习队友。评测代理只获得本局公开观测。','',
        f"在这套固定地图和队友中，综合变化的配对重采样 95% 区间为 [{a['limits'][0]:+.4f}, {a['limits'][1]:+.4f}]。按地图分别对 16 个开局编号有放回抽样，同图各条件共用抽样编号，共 10,000 次。区间只反映本套开局波动。",'',
        f"本地并行测量中，V25 单批最长 {c['max_batch_seconds']:.3f} 秒，单条件动作调用累计最长 {c['act_seconds']:.3f} 秒，单批最高进程 CPU 时间 {c['max_cpu']:.3f} 秒。计时包含本机负载影响，未在 OJ 的隔离环境验证。",'']
    if c['warn']:lines.extend([f"有 {len(c['warn'])} 个条件的本地计时超过参考时限，详见 logs/harbor-result.json。",''])
    lines.extend(['## 文件','',f"提交包为 \`oj.zip\`，SHA-256 为 \`{report['entry_hash']}\`。",'','对照原版保留在 \`base/oj.zip\`。完整分项、配对数据和冻结配置在 \`logs/\` 目录。',''])
    (R/'Harbor结果.md').write_text('\n'.join(lines),encoding='utf-8')
if __name__=='__main__':finish()
