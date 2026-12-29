"""Audit existing frozen runs, without changes to any policy or test condition."""
from lab25 import *
from compare26 import compare
SUITES=('harbor','opal')
MT={'open':'开阔','ring':'环形','bottleneck':'瓶颈','handoff':'隔断传递','multiroom':'多房间'}
LABELS={'overall':'综合','self':'已知图自协作','cross':'已知图陌生队友','transfer':'新图迁移','public_learned':'已知图学习型队友','public_rule':'已知图规则队友','new_self':'新图自协作','new_cross':'新图陌生队友','new_learned':'新图学习型队友','new_rule':'新图规则队友','public_multiroom':'已知多房间陌生队友','new_multiroom':'新多房间陌生队友'}
def metrics(doc,public_only=False):
    scores=[[],[],[],[]]
    for k in MT:
        sel=[r for r in doc['rows']if r['family']==k]
        def calc(known,role,learn=False):
            g=[r for r in sel if (r['split']=='public')==known and (r['role']==-1)==role and (not learn or r['partner'].startswith('live'))]
            assert g and all(len(r['orders'])==16 and r['mean']==np.mean(r['orders'])for r in g)
            return float(np.mean([r['orders']for r in g]))
        scores[0].append(calc(True,True))
        scores[1].append(calc(True,False))
        scores[2].append(calc(True,False,True))
        if not public_only:scores[3].append((calc(False,True)+calc(False,False))/2)
    d={key:float(np.mean(row))for key,row in zip(['self','cross','public_learned','transfer'],scores)if row}
    if not public_only:d['overall']=(2*d['self']+3*d['cross']+2*d['transfer'])/7
    return d
def check(name):
    pack=read(R/'logs/summit-files26.json')
    z=compare('summit',name,verbose=False)
    assert z['anchor']==ANCHOR and z['archive']==pack['archive']
    after=read(R/'logs'/f'summit-{name}.json')
    v=read(R/'logs'/f'base-{name}.json')
    assert v['archive']==ANCHOR
    for key,doc in [('base',v),('new',after)]:
        assert len(doc['rows'])==120==len({(r['map'],r['partner'],r['role'])for r in doc['rows']})
        for field,val in metrics(doc).items():assert abs(val-z['blocks'][field][key])<1e-10
    if name=='harbor':
        ref=read(R/'logs'/'beacon-harbor.json')
        by_id={m['id']:idx for idx,m in enumerate(ref['maps'])}
        assert ref['archive']==read(R/'logs/beacon-files26.json')['archive']
        assert all(r['orders']==s['orders'] for r,s in zip(ref['rows'],after['rows']) if by_id[r['map']]not in (1,3,4,5,6,7,9))
    return z
def public_check():
    from tournament25 import manifest,draw
    f=manifest('beacon','opal')
    sig=hashlib.sha256(json.dumps(f,sort_keys=True).encode()).hexdigest()
    wd=D/'matches'/sig[:24]
    assert read(wd/'suite.json')==f
    ref=sha(wd/'suite.json')
    candidate=read(R/'logs/summit-opal.json')
    assert all(f[k]==candidate[k]for k in f if k!='archive')
    rows=[]
    for i in range(10):
        v=read(wd/f'board{i:02d}.json')
        assert v['ref']==ref and v['archive']==f['archive']and v['id']==i
        assert len(v['rows'])==7
        for r,t in zip(v['rows'],draw(f,i)):
            assert all(r[k]==w for k,w in t.items())
        rows.extend(v['rows'])
    d=dict(**f,rows=rows)
    out=dict(beacon=metrics(d,True),summit=metrics(candidate,True),n=1120)
    d.update(comparison=out)
    save(R/'logs/beacon-public-opal.json',d)
    print(out)
    return out
def heath():
    root=R/'studies/heath'
    pack=read(R/'logs/beacon-files26.json')
    xs=sorted((root/'base').glob('*.json'))
    ys=sorted((root/'beacon').glob('*.json'))
    assert len(xs)==len(ys)==120,(len(xs),len(ys))
    cfg=defaultdict(list)
    cases=np.zeros((24,5,2,4,2),int)
    slots=[0,2,3,4,5]
    for f,g in zip(xs,ys):
        a,b=read(f),read(g)
        assert f.name==g.name
        for name in ('seeds','m','name','episode_set','partner_group','n'):assert a[name]==b[name]
        assert a['cfg']['agent']==ANCHOR and b['cfg']['agent']==pack['archive']
        assert dict(a['cfg'],agent=pack['archive'])==b['cfg']
        j=a['episode_set'];peer=a['partner_group']
        assert a['m']==709+j*5 and a['cfg']['n']==4 and a['cfg']['seed']==2751827
        assert peer not in cfg[j];cfg[j].append(peer)
        cases[j,slots.index(peer)]=np.stack((a['orders'],b['orders']),axis=-1)
    assert all(sorted(cfg[j])==slots for j in range(24))
    rng=np.random.default_rng(771259)
    boot=rng.integers(0,24,size=(12000,24))
    def two(q):
        diff=q[...,1]-q[...,0]
        p=diff.reshape(24,-1).mean(1)
        return dict(n=int(diff.size),base=float(q[...,0].mean()),new=float(q[...,1].mean()),delta=float(diff.mean()),
                 zeros=[int((q[...,j]==0).sum())for j in range(2)],by_map=p.tolist(),
                 maps=[int((p>0).sum()),int((p==0).sum()),int((p<0).sum())],intervals=np.quantile(p[boot].mean(1),[.025,.975]).tolist())
    out={k:two(v)for k,v in [('all',cases),('ppo',cases[:,1:3]),('learned',cases[:,:4]),('clones',cases[:,[0,3]]),('rule',cases[:,4]),('role0',cases[:,:,0]),('role1',cases[:,:,1])]}
    save(R/'logs'/'heath-beacon-vs-base.json',dict(agent=pack['archive'],anchor=ANCHOR,blocks=out,
            seed=2751827,maps=[709+i*5 for i in range(24)],run=sha(D/'ranges26.py'),script=sha(D/'landroll26.py')))
    print('heath',out['all'])
    return out
def row(label,v):
    return f"| {label} | {v['base']:.4f} | {v['new']:.4f} | {v['delta']:+.4f} |"

def note():
    reports=[read(R/'logs'/f'summit-{x}-vs-base.json')for x in SUITES]
    pk=read(R/'logs/summit-files26.json')
    bak=read(R/'logs/beacon-files26.json')
    assert all(d['archive']==pk['archive'] for d in reports)
    other=read(R/'logs/beacon-harbor-vs-base.json')['blocks']
    vals=[q['blocks']['overall']for q in reports]
    c=heath()
    op=public_check()
    dc=read(R/'variants/summit/package.json')['archive']
    assert pk['archive']==dc==sha(R/'oj.zip')==sha(R/'variants/summit/oj.zip')
    assert read(R/'package.json')['archive']==dc and (R/'SHA256SUMS').read_text().split()[0]==dc
    assert archive(R/'src')==dc
    lines=['# V26 Summit 提交说明','',
        '用于 OJ 的文件是本目录下的 [oj.zip](oj.zip)。只上传该 ZIP。本轮没有提交到 OJ。','',
        'SHA256 为 '+dc+'。','',
        f"压缩后 {pk['compressed']/1048576:.2f} MiB，解压后 {pk['uncompressed']/1048576:.2f} MiB，共 {pk['files']} 个文件。根目录入口为 submission.py，外部推理依赖为 NumPy。已核对全部文件摘要、Python 语法和 {pk['arrays']} 个无对象数组。",'',
        '## 正式成绩与版本','',
        '你回传的最佳 OJ 综合为 **12.660**，自协作 15.071，陌生队友 11.384，新图 12.162。按提交顺序将它关联到 V25，尚未通过正式平台的文件摘要确认。V26 正式分数未知。以下对照均为本地实测，无法直接推算正式 OJ 分数。','',
        'V25 基线压缩包的 SHA256 为 '+ANCHOR+'。','',
        '## 策略变化','',
        '7 张已知图根据当前回合的位置、转向、交互与持物变化估计队友的运动习惯，再选择适合的取料、装盘和出餐策略。证据不足时沿用原有策略。多房间和瓶颈策略还使用成对的强化学习训练分支，从同一状态出发，用相同随机数模拟队友的响应，比较不同任务选择的后续订单。','',
        '新图分别处理隔断传递、拥堵恢复和环形绕行。自协作会模拟交接后的剩余订单，再决定是否更换计划。训练记录在 build/act 各模型目录，主要脚本包括 looktrain26.py、pairpolicy26.py 和 signalscan26.py。封装脚本为 build/finish26.py。','',
        '## 比较口径','',
        '每套用课程地图生成器和模拟器运行 20 张地图、120 个条件、每条件 16 局、每局 400 步。逐局复用相同布局、开局、队友和随机流。对角色、队友、同类地图和五类地图逐层平均。自协作、已知图陌生队友、新图迁移的权重分别为 2/7、3/7、2/7。新图中自协作和陌生协作各占一半。区间按同一地图的开局配对重抽样 6,000 次，只描述本地样本波动。','',
        'Harbor 用于开发和回归检查。Opal 在封包后跑候选，使用不同开局、10 张不同的新图和独立训练的 PPO 队友。两套均使用两种公开规则队友及一种本地学习型队友进行已知图交叉测试，新图各用一种规则和一种学习型队友。','']
    for idx,q in enumerate(reports):
        d=q['blocks'];overall=d['overall'];cost=q['new_cost'];nm=q['suite'].title()
        lines+=['## '+nm,'','| 项目 | V25 | V26 Summit | 差值 |','|---|---:|---:|---:|']+[row(label,d[k])for k,label in LABELS.items()]+['',
                  f"综合差值的 95% 配对区间为 [{overall['limits'][0]:+.4f}, {overall['limits'][1]:+.4f}]。逐局有 {overall['wins']} 局增加、{overall['ties']} 局持平、{overall['losses']} 局减少。零单局从 {overall['zeros'][0]} 变为 {overall['zeros'][1]}。",'',
                  '| 陌生队友 | 已知图差值 | 新图差值 |','|---|---:|---:|']
        for key,desc in MT.items():lines.append(f"| {desc} | {d['public_'+key]['delta']:+.4f} | {d['new_'+key]['delta']:+.4f} |")
        lines+=['','逐图退步项如下。','']
        sub=[]
        for title,key in [('自协作','self'),('陌生队友','cross')]:
            for x in q['maps']:
                if x[key]['delta']<-1e-8:
                    sub.append(f"- {x['name']} 的{title}从 {x[key]['base']:.4f} 降到 {x[key]['new']:.4f}，差值 {x[key]['delta']:+.4f}。")
        lines+=(sub if sub else ['各图的两项平均值均未下降。'])
        lines+=['',f"本地初始化最长 {cost['init']:.3f} 秒，批量推理最长 {cost['batch']:.3f} 秒，单条件累计调用最长 {cost['peak']:.2f} 秒，120 条件累计策略调用 {cost['total']:.1f} 秒。分地图多进程复核，耗时与正式单 CPU Linux 环境存在差异。",'']
    v=c['all']
    lines+=['## 多房间补充检查','',
        '额外生成 24 张多房间图。每图 5 种队友，每种交换角色后各 4 局，共 960 局。对照使用 Beacon 和 V25。本地快速模拟器的补充检查单独统计。已核对 Summit 和 Beacon 的新图入口及依赖文件相同，并比较了两者在 Harbor 新图上的全部 800 局结果。','',
        '| 范围 | V25 | Beacon | 差值 |','|---|---:|---:|---:|']
    for k,label in {'all':'全部','ppo':'PPO','clones':'模仿学习','rule':'规则','role0':'角色 0','role1':'角色 1'}.items():lines.append(row(label,c[k]))
    lines+=['',f"按地图平均有 {v['maps'][0]} 张提升、{v['maps'][1]} 张持平、{v['maps'][2]} 张退步。按整图配对重抽样的 95% 差值区间为 [{v['intervals'][0]:+.4f}, {v['intervals'][1]:+.4f}]。",'',
        '## 保留候选','',
        f"同轮候选 [Beacon](variants/beacon/oj.zip) 的 Harbor 综合为 {other['overall']['new']:.4f}。Summit 相对它的差值为 {vals[0]['new']-other['overall']['new']:+.4f}。两包都在 Opal 的 10 张已知图运行了 1,120 局，Beacon 未单独运行 Opal 的新图，不能报告其 Opal 全套分数。",'',
        '| 已知图对照 | Beacon | Summit | Summit 减 Beacon |','|---|---:|---:|---:|']
    for key,label in [('cross','陌生队友'),('public_learned','学习型队友')]:
        for title,prev,next_ in [('Harbor',other[key]['new'],reports[0]['blocks'][key]['new']),('Opal',op['beacon'][key],op['summit'][key])]:
            lines.append(f"| {title} {label} | {prev:.4f} | {next_:.4f} | {next_-prev:+.4f} |")
    lines+=['','Beacon 的 SHA256 为 '+bak['archive']+'。','',
        '[上一版 V25](base/oj.zip) 保持原样。[Harbor 对照](logs/summit-harbor-vs-base.json)、[Opal 对照](logs/summit-opal-vs-base.json)、[多房间对照](logs/heath-beacon-vs-base.json)、[Opal 已知图复核](logs/beacon-public-opal.json) 和 [提交文件清单](package.json) 均保存在本地。','']
    (R/'V26结果.md').write_text('\n'.join(lines),encoding='utf8')
if __name__=='__main__':
    for task in sys.argv[1:]:
        if task=='finish':note()
        elif task=='heath':heath()
        elif task=='public':public_check()
        else:check(task)
