"""Evaluate motion predictors from identical observed trajectories and random streams."""
from fork25 import *
import fork25
from rollinfo25 import deck
GROUPS={'slate':'live49-0,live49-192,live50-0,live50-96,live51-32,live51-160,live54-64,live54-128','scout':'live52-0,live52-128,live55-64,live55-160'}
def groups(m,s):
    if s=="probe" and m in (2,8):return dict(ppo=deck("evolve",m),mates=deck("crew",m)[:4],students=deck("crew",m)[4:],late=deck("long",m),early=deck("novice",m))
    if s=='probe':return dict(ppo=deck('evolve',m),pg=deck('meals',m),cold=deck('cold',m))
    g=GROUPS[s].split(',')
    return dict(imit=[a for a in g if a.endswith('-0')],ppo=[a for a in g if not a.endswith('-0')])
def run(m,tag,s,tt,st,ed,skip,types,init='atlas',g=4910):
    guard(g)
    fork25.getfamilies=lambda m:groups(m,s)
    obj=Roller(m,'long'if m==8 else 'pass'if m==2 else 'vigil'if tag=='pears' else 'lookroom'if m==9 else'look',None,s,init)
    output=D/'forks'/f'pair{m}_{s}_{tag}_{tt}.json'
    root=ACT/tag
    data=dict(m=m,study=s,tag=tag,fork=tt,baseline=obj.base.tolist(),family=obj.group.tolist(),side=obj.side.tolist(),
         actors=obj.signature,group=obj.names,peers=obj.ids[:,1].tolist(),rows=[])
    if output.exists():
        prev=read(output);assert all(prev[k]==v for k,v in data.items()if k!='rows')
        data=prev
    known={(r['at'],r['config'])for r in data['rows']}
    epochs=sorted(int(p.stem[3:])for p in root.glob('net*.npz')if st<=int(p.stem[3:])<=ed and int(p.stem[3:])%skip==0)
    if not epochs:return
    if not data['rows']:
        ref=obj.test(tag,epochs[0],400)
        assert np.array_equal(ref[:,0],obj.base)
        assert ref[:,2].sum()<max(4,len(ref)*.15),ref[:,2].sum()
    for at in epochs:
        for cfg in types:
            if (at,cfg)in known:continue
            if available()<g-1000:guard(g)
            y=obj.test(tag,at,tt,cfg)
            obj.show(y,(m,s,tag,tt,at,cfg))
            item=dict(at=at,config=cfg,score=y[:,0].tolist(),stuck=y[:,5].tolist(),sha=sha(root/f'net{at}.npz'))
            data['rows'].append(item)
            save(output,data)
def table(m,tag,tt=21,top=3):
    combined=defaultdict(dict)
    for s in ['probe','slate','scout']:
        f=D/'forks'/f'pair{m}_{s}_{tag}_{tt}.json'
        if not f.exists():continue
        q=read(f)
        a=np.asarray(q['baseline']);g=np.asarray(q['family']);ids=np.asarray(q['peers'])
        for r in q['rows']:
            e=r['at'],r['config']
            y=np.asarray(r['score']);delta=y-a
            d=combined[e]
            for family in set(g):
                k=family if s=='probe'else 'student' if family=='imit'else 'hold'
                d.setdefault(k,[]).extend(delta[g==family])
            d.setdefault('zero',[]).extend((y==0)*1-(a==0))
            d.setdefault('worst',[]).extend([delta[ids==j].mean() for j in set(ids)])
    z=[]
    for key,d in combined.items():
        vals=[round(np.mean(d.get(k,[0])),3)for k in (['ppo','mates','students','late','early','student','hold']if m in (2,8)else ['ppo','pg','cold','student','hold'])]
        z.append((key,vals,sum(d['zero']),np.min(d['worst'])))
    z.sort(key=lambda x: np.dot(([1,1,.55,.6,.5,.65,1.4] if m in (2,8)else [1,.85,.45,1,1.4]),x[1])-.015*x[2],reverse=True)
    for k,v,y,w in z[:top]:print(m,tag,k,*v,'zero',y,'min',round(w,2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('m',type=int);p.add_argument('tags',nargs='+')
    p.add_argument('--tt',type=int,default=21);p.add_argument('--start',type=int,default=150);p.add_argument('--end',type=int,default=5000)
    p.add_argument('--skip',type=int,default=300);p.add_argument('--flags',nargs='+',type=int,default=[0,1])
    args=p.parse_args()
    for tag in args.tags:
        for s in ['probe','slate','scout']:run(args.m,tag,s,args.tt,args.start,args.end,args.skip,args.flags)
        table(args.m,tag,args.tt)

