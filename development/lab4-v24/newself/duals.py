"""Offline frozen geometry estimates from material-balance LP."""
from collections import deque
from functools import lru_cache
import numpy as np

def solve(A,b,i=0):
    m,n=A.shape
    T=np.zeros((m+1,n+1))
    T[:-1,:-1]=A
    T[:-1,-1]=b
    T[-1,i]=-1
    basic=np.arange(n,m+n)
    var=np.arange(n)
    for it in range(2048):
        j=T[-1,:-1].argmin()
        if T[-1,j]>=-1e-7:break
        col=T[:-1,j]
        k=np.divide(T[:-1,-1],col,where=col>1e-7,out=np.full(m,np.inf)).argmin()
        x=T[k,j]
        if x<=1e-7:break
        r=T[k].copy()
        r[j]=1.
        r/=x
        idx=np.flatnonzero(T[:,j])
        q=T[idx,j]
        T[idx,j]=0.
        T[idx]-=q[:,None]*r
        T[k]=r
        basic[k],var[j]=var[j],basic[k]
    s=np.zeros(m+n)
    s[basic]=T[:-1,-1]
    return s[:n],it

def geometry(k,sites):
    D={}
    offsets=(-k.w,k.w,1,-1)
    for origin in k.floor:
        d={origin:0};q=[origin]
        for x in q:
            for diff in offsets:
                p=x+diff
                if p in k.floor and p not in d:
                    d[p]=d[x]+1;q.append(p)
        for s in range(4*origin,4*origin+4):
            for y in sites:
                if y//4 in d:D[s,y]=1 if y==s else 2+min(d[y//4],d.get(y//4-offsets[y%4],9999))
    return D

def estimate(k,coef=None,allcost=True):
    O,B,X=k.onions[0],k.plates[0],k.goals[0]
    ass={c:tuple(s for s,v in k.dist[c].items() if v==1)for c in k.dist}
    walls=[c for c in k.counters if len(ass[c])>=2]
    direct=[O,B,X]+list(k.pots)
    sites=direct+walls
    pose=[s for c in sites for s in ass[c]]
    d=geometry(k,pose)
    loc={s:c for c in sites for s in ass[c]}
    job=[]
    # post-state, pre-inventory, payoff
    for s in pose:
        c=loc[s]
        if c==O:job.append((s,3,1,{}))
        elif c==B:job.append((s,5,1,{}))
        elif c==X:job.append((s,1,9,{'meal':1}))
        elif c in k.pots:
            job.append((s,1,3,{c:1}))
            job.append((s,9,5,{c:-3,('hot',c):-1.}))
        else:
            for h in [3,5,9]:
                job.append((s,h,1,{(h,c):-1}))
                job.append((s,1,h,{(h,c):1}))
    cost={}
    if coef is None:coef=(27.,20.)
    for c in k.pots:cost[c]=coef[int(len(ass[c])>1)]
    index={'meal':0}
    bounds=[]
    for s,h in sorted(set((s,h)for s,h,_,_ in job)):
        i=index.setdefault((s,h,'state'),len(index))
        for q,g,u,r in job:
            if u!=h or (s,q) not in d:continue
            j=index.setdefault((q,g,'state'),len(index))
            if i==j:continue
            parts=[(index.setdefault(key,len(index)),v)for key,v in r.items()]
            bounds.append((i,j,parts,d[s,q]*.5))
    A=np.zeros((len(bounds)+1,len(index)))
    b=np.ones(len(bounds)+1)
    for u,(i,j,parts,dt) in enumerate(bounds):
        A[u,i]=-1.;A[u,j]=1.
        for idx,value in parts:A[u,idx]=value
        b[u]=dt
    for c in k.pots:
        col=index['hot',c]
        A[:,col]+=b/cost[c]
    result,it=solve(A,b)
    vals=dict(zip(index,result))
    weight=.5*(1.-sum(vals['hot',c]/cost[c] for c in k.pots))
    gain={}
    for s in k.moves:
        for h in [1,3,5,9]:
            targets=[]
            for q,g,u,r in job:
                if u!=h or (s,q) not in d:continue
                reward=vals[q,g,'state']+sum(vals[key]*v for key,v in r.items())
                targets.append((float(reward-weight*d[s,q]),q))
            if targets:gain[s,h]=sorted(targets,reverse=True)
    return vals,gain,float(weight),cost,it

if __name__=='__main__':
    import time, json
    from baseline import D,FAM,kitchen,initial
    for f in FAM:
        for path in sorted((D/'records').glob(f+'*.json')):
            r=json.loads(path.read_text())
            k=kitchen(initial(r['spec'],0))
            t=time.perf_counter()
            vals,gain,w,cost,it=estimate(k)
            meal=vals['meal']; sup=400/meal if meal>.1 else 999
            y=np.mean(list(map(len,r['orders'])))
            print(f,r['m'],round(y,2),round(sup,2),round(sup-y,2),round(w,2),[round(vals[c],2)for c in k.pots],it,round(time.perf_counter()-t,3))
