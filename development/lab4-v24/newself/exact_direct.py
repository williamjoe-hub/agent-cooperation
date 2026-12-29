"""Exhaustive collision-aware event table with no intermediate shelves.

Start from actual states. Permit either ingredient at any time. Between
interactions, waiting can only create additional opportunities while the
reach masks are growing. A delayed interaction with the same target is
unnecessary when every peer pose is also possible after acting earlier.
"""
from cadence24b import Shift,Layout,progress,solve,rate
from inspect_routes import D,get,step
from screen24 import wait_memory
from baseline import clean,mem
import numpy as np
import json,sys,time,gc

class Full(Shift):
    def __init__(self,k,compress=False):
        super().__init__(k,(),64,0)
        self.gap=100
        self.compress=compress
        self.unladen=tuple((y,0,item,0,0)for j,item in enumerate((3,5))for y in self.at[j])
        self.plate_mask=sum(1<<u for u in self.at[1])
        self.bP=tuple(k.link[k.plates[0],p]for p in k.pots)
        self.min_plate=min(self.bP)

    def jobs(self,a,b,v,w,s):
        if a==1:return self.unladen
        return super().jobs(a,b,v,w,s)

    def canonical(self,z):
        x,m,a,b,v,w,s=z
        if a==5 or b==5:return z
        u=0 if 0<v<=min(20,self.bP[0]) else v
        t=0 if 0<w<=min(20,self.bP[1]) else w
        return (x,m,a,b,u,t,s)if u!=v or t!=w else z

    def edges(self,z):
        if not self.compress:
            yield from super().edges(z)
            return
        for child,d,r,f in super().edges(z):
            yield self.canonical(child),d,r,f


class Solver(Layout):
    def __init__(self,k,zs,cap=240000,compress=True,network=None):
        self.k=k
        self.beta=rate(k)
        self.net=c=Full(k,compress) if network is None else network
        if c.limit>=40:raise OverflowError("movement radius")
        self.states=states=[]
        self.index=index={}
        ptr=[];rows=[]
        for z in zs:
            x=c.translate(z)
            if x not in index:
                index[x]=len(states);states.append(x)
        for i,z in enumerate(states):
            if len(states)>cap or len(rows)>1500000:raise OverflowError((len(states),len(rows)))
            ptr.append(len(rows))
            for child,d,r,f in c.edges(z):
                j=index.get(child)
                if j is None:
                    j=index[child]=len(states);states.append(child)
                rows.append((i,j,r,d,f))
            if len(rows)==ptr[-1]:rows.append((i,i,0,900,0))
        self.edges=np.asarray(rows,np.int32)
        del rows
        self.eta,self.policy=solve(states,self.edges,ptr,cap=36)

    def best(self,z,h):
        n,p=self.bridge(z,((4,4),),h,0,0,0,True)
        assert len(p)<=h
        served=0
        for a,b in p:
            z,r=step(self.k,z,a,b);served+=r
        assert n==served,(n,served,p[:4])
        return n,p


def test(m,old,base,save=False,compress=True):
    row,k,zs,paths=get(m)
    current=[];eligible=[]
    for i,(z,path)in enumerate(zip(zs,paths)):
        for a,b in path[:12]:z,_=step(k,z,a,b)
        if not z[5]:eligible.append(i)
        current.append(z)
    t=time.perf_counter()
    g=Solver(k,zs+[current[i]for i in eligible],compress=compress)
    first=[];later=[];pure=[];extra=[];confirmed=0;route=[]
    for i,(z,p) in enumerate(zip(zs,paths)):
        count=old['old'][i]
        proposal=count+max(old['later'][i],base['late'][i])
        n,v=g.best(z,400)
        raw=count+max(0,old['first'][i],base['first'][i])
        early,ep=g.best(current[i],388)if i in eligible else (0,())
        pure.append(n-raw)
        first.append(n)
        later.append(max(0,early-proposal))
        extra.append(max(0,n-proposal))
        seen=False
        for j,(a,b)in enumerate(p):
            if any(act==5 and z[u]//4+(-k.w,k.w,1,-1)[z[u]%4]in k.counters for u,act in enumerate((a,b))):
                seen=True;break
            z,d=step(k,z,a,b)
            if j+1>=row['orders'][i][-1]:break
        if not seen:
            assert n>=count,(m,i,n,count)
            confirmed+=1
        if save:route.append([v,ep])
    return dict(states=len(g.states),edges=len(g.edges),first=first,later=later,pure=pure,
                additional=extra,confirmed=confirmed,memory=mem(),time=round(time.perf_counter()-t,3),route=route)


if __name__=='__main__':
    args=sys.argv[1:]
    compress='--plain' not in args
    if not compress:args.remove('--plain')
    p=D/('exact_direct.json'if compress else 'plain_direct.json')
    data=json.loads(p.read_text())if p.exists()else {}
    old=json.loads((D/'n30.json').read_text())
    base=json.loads((D/'n32.json').read_text())
    if args==['open']:args=[m for m in old if int(m)//10000 in (254,330)]
    if args==['ring']:args=[m for m in old if int(m)//10000 in (252,328)]
    if args==['all']:args=list(old)
    for m in args:
        if m not in data:
            clean();gc.collect();wait_memory()
            try:q=test(m,old[m],base[m],compress=compress)
            except OverflowError as exc:print(m,'oversize',exc,flush=True);continue
            data[m]=q;p.write_text(json.dumps(data))
        row=data[m]
        if not compress:
            org=json.loads((D/'exact_direct.json').read_text())[m]
            for key in ('first','later','pure','additional'):assert org[key]==row[key],(m,key,org[key],row[key])
        print(m,row['states'],row['edges'],'rate',sum(row['first'])/16,'possible',sum(row['additional']),'novel',sum(max(0,a)for a in row['pure']),'t12',sum(row['later']),'checked',row['confirmed'],'sec',row['time'],'rss',row['memory'][0],flush=True)
