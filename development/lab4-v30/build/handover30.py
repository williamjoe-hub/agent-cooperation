"""Audit the already frozen ZIP archives and the existing completed runs. No rollout or training."""
from setup30 import *
from results30 import checked,SUITES
from collections import Counter
import shutil
import argparse

KNOWN=('cove','tropic','palma','pomelo')
RULES={'balanced','delivery','patient'}
NAMES={'multiroom':'多房间','ring':'环形','open':'开阔','bottleneck':'瓶颈','handoff':'隔断传递'}
ROWS=[('overall','综合'),('self','已知图自协作'),('cross','已知图陌生队友'),('transfer','新图迁移'),('public_learned','已知图学习型队友'),('new_learned','新图学习型队友'),('new_self','新图自协作'),('new_cross','新图陌生队友')]
ROWS+=[('new_'+f,'新图'+label+'与陌生队友')for f,label in NAMES.items()]
ROWS.append(('new_multiroom_learned','新图多房间与学习型队友'))
def audit(tag,suite,manifest,ref):
    file=HOME/'logs'/f'{tag}-{suite}.json'
    q=read(file);rows=q['rows']
    assert manifest[tag]['archive']==q['archive']
    assert len(rows)==120 and len(q['maps'])==20
    assert len({(v['map'],v['partner'],v['role'])for v in rows})==120
    for k in ('name','ids','partners','maps','training','seed','actors','source','code','runner27'):assert q[k]==ref[k],k
    for v,b in zip(rows,ref['rows']):
        for k in ('map','split','family','partner','role','env_seeds','seeds0','seeds1','random_spawn','swap_starts'):
            assert v[k]==b[k],(k,tag,suite)
        assert len(v['orders'])==16 and all(type(y)is int and y>=0 for y in v['orders'])
        assert v['mean']==sum(v['orders'])/16
    y=np.asarray([v['orders'] for v in rows],'i')
    index={h['id']:j for j,h in enumerate(q['maps'])}
    mid=np.array([index[r['map']] for r in rows])
    fam=np.array([r['family']for r in rows]);known=mid<10
    selfplay=np.array([r['role']==-1 for r in rows])
    learned=(~selfplay)&np.array([r['partner']not in RULES for r in rows])
    assert (known&selfplay).sum()==10 and (known&~selfplay).sum()==60 and (~known).sum()==50
    mass=np.empty(120)
    for j in range(20):
        use=mid==j
        assert use.sum()==(7 if j<10 else 5)
        sub=use&~selfplay
        assert (use&selfplay).sum()==1
        assert len(set(rows[i]['partner']for i in np.flatnonzero(sub)))==sub.sum()//2
        for tag0 in set(rows[i]['partner'] for i in np.flatnonzero(sub)):
            assert sorted(rows[i]['role'] for i in np.flatnonzero(sub)if rows[i]['partner']==tag0)==[0,1]
        family=fam[use][0]
        count=((fam==family)&(known==(j<10))&selfplay).sum()
        mass[use&selfplay]=(2 if j<10 else 1)/(35*count)
        mass[sub]=(3 if j<10 else 1)/(35*count*sub.sum())
    assert abs(mass.sum()-1.)<1.e-9
    masks=dict(overall=mid>=0,self=known&selfplay,cross=known&~selfplay,transfer=~known,
            public_learned=known&learned,new_learned=~known&learned,new_self=~known&selfplay,
            new_cross=~known&~selfplay,new_multiroom_learned=~known&learned&(fam=='multiroom'))
    masks.update({'new_'+f:~known&~selfplay&(fam==f)for f in NAMES})
    obs=y.mean(1)
    result={k:float(np.average(obs[x],weights=mass[x])) for k,x in masks.items()}
    assert abs(result['overall']-(2*result['self']+3*result['cross']+2*result['transfer'])/7)<1.e-8
    if tag!='cove':
        comp=HOME/'logs'/f'{tag}-{suite}-vs-cove.json'
        if comp.exists():
            check=read(comp)
            assert check['archive']==q['archive'] and check['anchor']==ref['archive']
            for k in result:
                if k in check['blocks']:assert abs(check['blocks'][k]['new']-result[k])<1.e-7
    perf=dict(init=max(r['init_seconds'] for r in rows),batch=max(r['max_batch_seconds'] for r in rows),
              single=max(r['act_seconds'] for r in rows),suite=sum(r['act_seconds'] for r in rows),
              cpu=sum(r['cpu']for r in rows),cpupeak=max(r['max_cpu']for r in rows),cpusingle=max(r['cpu']for r in rows))
    assert perf['init']<30 and max(perf['batch'],perf['cpupeak'])<5 and max(perf['single'],perf['cpusingle'])<120
    assert max(perf['suite'],perf['cpu'])<1800
    return dict(log=sha(file),scores=result,perf=perf,zero=int((y==0).sum())),y,mass,mid

def ledger(tags,suites,commit=False):
    meta={t:checked(t) for t in tags}
    records={};scores={};raw={};mass={};row={}
    for suite in suites:
        ref=read(HOME/'logs'/f'cove-{suite}.json')
        for t in tags:
            records[t,suite],raw[t,suite],mass[suite],row[suite]=audit(t,suite,meta,ref)
    for t in tags:
        vals=[records[t,s]for s in suites]
        scores[t]={k:float(np.mean([v['scores'][k]for v in vals]))for k,_ in ROWS}
        scores[t]['zeros']=sum(v['zero']for v in vals)
        print(t,*[round(scores[t][k],6)for k in ('overall','self','cross','transfer','new_multiroom','new_multiroom_learned','new_learned','zeros')])
    top=max(tags,key=lambda t:(scores[t]['overall'],-scores[t]['zeros']))
    if not commit:return
    assert set(suites)==set(SUITES) and tuple(tags)==KNOWN
    others=[v for v in ['cove','palma','tropic','pomelo']if v!=top]
    def diff(t,k):return scores[top][k]-scores[t][k]
    observations={}
    for t in others:
        rng=np.random.default_rng(480008)
        bs=np.zeros(6000);wins=losses=ties=0
        for s in suites:
            d=raw[top,s]-raw[t,s]
            wins+=int((d>0).sum());losses+=int((d<0).sum());ties+=int((d==0).sum())
            for j in range(20):
                ix=row[s]==j
                z=mass[s][ix]@d[ix]
                bs+=z[rng.integers(0,16,(6000,16))].mean(1)/len(suites)
        assert wins+losses+ties==7680
        observations[t]=dict(delta=diff(t,'overall'),interval=np.quantile(bs,[.025,.975]).tolist(),wins=wins,losses=losses,ties=ties)
    cap=lambda t:t.capitalize()
    lines=['# 第 20 组 · V30 提交包核验','',
         f'本轮推荐 **{cap(top)}**。四套本地综合均分为 **{scores[top]["overall"]:.4f}**，距本地目标 13.000 还差 {max(0.,13-scores[top]["overall"]):.4f}。按完整四套的平均分选包。','',
         f'[可提交的 ZIP](oj.zip) 与 [{cap(top)} 实测原包](variants/{top}/oj.zip) 逐字节一致。SHA256 为 '+chr(96)+meta[top]['archive']+chr(96)+'。','',
         '最近一次用户回传的正式 OJ 为 12.789，参考为 13.038。本轮未提交 OJ。隐藏地图和队友与本地不同，无法用本地分差换算正式分数。','',
         '## 同条件实测','',
         '四套各 120 个条件，每个条件 16 局，每版共 7,680 局。逐项核对了地图、对手、角色、出生点设置、环境与双方随机种子。每套先按角色、队友、地图和地图类别分层汇总，再以 2∶3∶2 合并已知图自协作、已知图陌生队友和新图迁移，四套等权。','']
    def table(head,rows):
        lines.append('| '+' | '.join(head)+' |')
        lines.append('| :-- |'+' --: |'*(len(head)-1))
        for r in rows:lines.append('| '+' | '.join(map(str,r))+' |')
        lines.append('')
    prev='palma' if top!='palma' else 'pomelo'
    header=['项目',*map(cap,tags),'推荐版比 Cove','推荐版比 '+cap(prev)]
    def scoreline(k,values):
        return [k,*[f'{values[t]:.4f}'for t in tags],f'{values[top]-values["cove"]:+.4f}',f'{values[top]-values[prev]:+.4f}']
    table(header,[scoreline(cap(s),{t:records[t,s]['scores']['overall']for t in tags})for s in suites]+[scoreline('均分',{t:scores[t]['overall'] for t in tags})])
    lines+=['## 分项与退步','']
    table(header,[scoreline(label,{t:scores[t][k]for t in tags})for k,label in ROWS[1:]])
    lines+=['学习型队友一栏汇总本地学习策略，去掉透明规则队友后按原权重归一化。多房间等分项仅含新图陌生队友。','',
            '## 配对稳定性','']
    table(['推荐版相对','综合变化','95% 配对区间','多单局','少单局','持平局'],[
          [cap(t),f"{v['delta']:+.4f}",f"{v['interval'][0]:+.4f} 至 {v['interval'][1]:+.4f}",v['wins'],v['losses'],v['ties']] for t,v in observations.items()])
    lines+=['在每张固定地图内同步重采样各队友、角色对应的 16 个开局，重复 6,000 次。区间只反映固定样本内的开局波动，未覆盖更换地图、伙伴或多次选模带来的不确定性。','',
            '## 时间和文件检查','',
            '各列为本机观测到的最大值，时间单位为秒。累计推理时间只统计策略调用，未计入离线评测排队。','']
    table(['版本','零单局','初始化','单批','单条件','单套累计','ZIP 大小（MiB）'],[
         [cap(t),str(scores[t]['zeros'])+' / 7680',*[f"{max(records[t,s]['perf'][k]for s in suites):.3f}"for k in ('init','batch','single','suite')],f"{meta[t]['size']/1048576:.2f}"] for t in tags])
    for t in tags:lines += [f"- [{cap(t)} 原包](variants/{t}/oj.zip)  "+chr(96)+meta[t]['archive']+chr(96)]
    lines+=['','所有原包都保留在各自版本目录。解压后根目录包含 submission.py，已核对文件总数、解压体积、每个文件的哈希与 Python 语法。','']
    origin=archive30(top);target=HOME/'oj.zip'
    assert target.exists()and sha(target)in {meta[t]['archive']for t in tags}
    if sha(origin)!=sha(target):
        tmp=HOME/('oj-'+top+'.verified')
        assert not tmp.exists()
        shutil.copyfile(origin,tmp)
        assert sha(tmp)==meta[top]['archive']
        tmp.replace(target)
    assert sha(target)==sha(origin)==meta[top]['archive']
    with target.open('rb')as a,origin.open('rb')as b:
        while True:
            x=a.read(1<<20);assert x==b.read(1<<20)
            if not x:break
    doc=dict(recommended=top,sha256=sha(target),size=target.stat().st_size,history=observations,
             results={t:dict(sha256=meta[t]['archive'],means=scores[t],suites={s:records[t,s]for s in suites})for t in tags},audit=sha(Path(__file__)))
    save(HOME/'handover30.json',doc)
    (HOME/'V30-交付核验.md').write_text('\n'.join(lines),encoding='utf8')
    print('selected',top,sha(target),observations)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--commit',action='store_true')
    parser.add_argument('--suites',nargs='+',default=SUITES)
    parser.add_argument('--tags',nargs='+',default=KNOWN)
    cfg=parser.parse_args();ledger(cfg.tags,cfg.suites,cfg.commit)

