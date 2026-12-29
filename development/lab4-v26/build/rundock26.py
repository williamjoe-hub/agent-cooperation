"""Prefix-matched stochastic rollouts on the connected development worlds."""
from lab25 import *
from reportco26 import points,groups,world,layout,doc,who,TIMES
from rollinfo25 import path
from arrival25 import predict,bank
from fork25 import Roller
import fork25,drive25,argparse
def onset(meta,p,mode):
    t=meta[:,:,3];bad=meta[:,:,5];ok=meta[:,:,6];dry=meta[:,:,7]
    pause=meta[:,:,10];still=meta[:,:,11];same=meta[:,:,12];jams=meta[:,:,13];last=meta[:,:,15]
    rule,bc,warm=[p[:,:,i]for i in range(3)]
    guard=(ok==0)&(bad>=np.maximum(2,.102*t))
    fail=(dry>=24)|(pause>7)|(still>=12)|(same>=19)
    if mode==0:g=np.ones_like(t,dtype=bool)
    if mode==1:g=t>=21
    if mode==2:g=guard
    if mode==3:g=guard&(warm>.72)
    if mode==4:g=guard&fail
    if mode==5:g=guard&((warm>.93)&(t>=14)|((warm>.45)&fail))
    if mode==6:g=guard&(dry>=34)
    if mode==7:g=guard&((t>60)&(last<1)|(dry>=32))
    if mode==8:g=guard&(dry>=28)&(warm>.31)
    if mode==9:g=guard&(warm>.85)&(bad>=np.maximum(4,.18*t))&(t>=21)
    if mode==10:g=guard&((dry>=26)|((t>=68)&(last<.018*(t-18))))
    if mode==11:g=guard&((jams>.19*t)&(t>=14)|(same>24)|(dry>=27))
    return np.where(g,t,400).min(axis=1).astype(int)
def setup(j,typ,prob,study,tag):
    name=doc(j)
    m=world(j);spec=layout(j)
    members=[b for b in groups(j)if b<4]
    actors=[who(j,b)for b in members]
    fork25.getfamilies=lambda m:{'ppo':actors}
    fork25.public=drive25.public=lambda:{m:spec}
    u=Roller(m,typ,None,name,'base')
    features,meta=points(j)
    if prob:
        p=predict(features,bank(D/'clues'/f'coast{prob}.npz'))
    else:p=np.zeros((len(meta),3),'f')
    sel=meta[:,1]<4
    t=len(TIMES);v=meta.shape[1]
    meta=meta[sel].reshape(-1,t,v);p=p[sel].reshape(-1,t,3)
    assert len(meta)==len(u.tr)
    return u,meta,p
def evaluate(a):
    guard(a.guard)
    sub=D/'forks'/a.study
    sub.mkdir(parents=True,exist_ok=True)
    for j in range(a.first,a.last):
        name=doc(j);m=world(j);target=sub/f'{a.tag}_{j}_{a.gate}.json'
        if not all(path('base',m,who(j,b),name).exists()for b in groups(j)):continue
        if available()<3350:guard(4150)
        obj,meta,p=setup(j,a.method,a.gate,a.study,a.tag)
        rows=[];todo=set()
        if target.exists():
            data=read(target);assert data['episodes']==len(meta);rows=data['rows']
        seen={(r['at'],r['config'],r['mode'])for r in rows}
        data=dict(m=m,j=j,g=world(j)%5,origin=name,episodes=len(meta),tag=a.tag,peers=obj.names,base=obj.base.tolist(),ids=obj.ids[:,1].tolist(),rows=rows)
        times={k:onset(meta,p,k)for k in a.modes}
        for ep in a.epochs:
            if not (D/'act'/a.tag/f'net{ep}.npz').exists():continue
            for config in a.flags:
                for key,t in times.items():
                    if (ep,config,key)in seen:continue
                    if available()<3100:guard(4200)
                    s=obj.test(a.tag,ep,t,config)
                    assert (s[t==400,0]==obj.base[t==400]).all()
                    assert s[:,2].sum()<max(4,len(s)*.15)
                    row=dict(at=ep,config=config,mode=key,z=int(s[:,2].sum()),score=s[:,0].tolist(),at_step=t.tolist())
                    rows.append(row)
        save(target,data)
        print('done',a.tag,j,len(meta),len(rows),flush=True)
def summary(study,tag,g=0,top=4,js=range(64,96)):
    root=D/'forks'/study
    rows=defaultdict(list)
    for j in js:
        path=root/f'{tag}_{j}_{g}.json'
        if not path.exists():continue
        d=read(path)
        base=np.array(d['base'])
        for row in d['rows']:
            k=(row['at'],row['mode'],row['config']);y=np.array(row['score'])
            rows[k].append(np.stack([base,y,y-base,d['ids'],np.full(len(y),d['g']),np.full(len(y),j)],axis=1))
    out=[]
    for k,data in rows.items():
        z=np.vstack(data)
        by=[np.mean(z[z[:,4]==c,2]).round(3) for c in [0,1,2,4]if np.any(z[:,4]==c)]
        extra=[np.mean(z[z[:,3]==c,2]).round(3)for c in np.unique(z[:,3])]
        out.append((float(z[:,2].mean()),k,len(z),int(np.sum(z[:,0]==0)),int(np.sum(z[:,1]==0)),by,extra))
    print(study,tag,len(out))
    for gain,k,n,old,new,by,per in sorted(out,reverse=True)[:top]:print(k,n,round(gain,3),old,new,*by,'|',*per)
    return out
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('study');q.add_argument('method');q.add_argument('tag')
    q.add_argument('--epochs',nargs='+',type=int,required=True);q.add_argument('--modes',nargs='+',type=int,default=[0,2,4,7])
    q.add_argument('--flags',nargs='+',type=int,default=[0,1]);q.add_argument('--first',type=int,default=64);q.add_argument('--last',type=int,default=96)
    q.add_argument('--guard',type=int,default=4400);q.add_argument('--gate',type=int,default=0);a=q.parse_args()
    evaluate(a);summary(a.study,a.tag,a.gate)

