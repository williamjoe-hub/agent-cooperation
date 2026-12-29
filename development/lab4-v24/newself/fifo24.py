"""Small Pareto schedules for independent production and consumption."""
from functools import lru_cache
from handoff8 import walk,make,consume
from pair22 import realized
from itertools import zip_longest
from operator import itemgetter

@lru_cache(16)
def sequence(k,feed,cap=32):
    source=k.onions[0]
    left=next(s for s,v in k.dist[source].items()if v==1 and s in k.feed)
    right=next(s for s,v in k.dist[k.goals[0]].items()if v==1 and s not in k.feed)
    bridges=k.bridge
    span=len(bridges)
    empty=(0,)*span
    st=[(0,0,0,0,left,right,0,0,0,empty,None,None,0)]
    plans={}
    totals=0
    low={b:min(k.link[k.onions[0],b],k.link[k.plates[0],b])for b in bridges}
    geom={}
    def offers(s,t,j,bowl):
        key=s,t,j,bowl
        if key in geom:return geom[key]
        places=[]
        for bi,(b,path,dt,x) in enumerate(make(k,s,bowl)):
            _,take,fill,sell,y=consume(k,t,b,bowl)[j]
            places.append((bi,b,x,y,dt,len(take),len(fill),len(sell),k.dist[k.onions[0]][x],k.dist[k.plates[0]][x]))
        geom[key]=places
        return places
    for depth in range(88):
        new={}
        for ao,ab,c,rank,s,t,u,v,a,slots,prev,first,n in st:
            if c>397:continue
            for j,old in enumerate((u,v)):
                bowl=old>2
                for bi,b,x,y,dt,grab,fill,sell,dx,db in offers(s,t,j,bowl):
                    place=max(a+dt,slots[bi])
                    got=max(c+grab if depth else 0,place+feed)
                    done=got+fill
                    if bowl:
                        done=max(old,done)+sell
                        val=0
                    else:val=old+1 if old<2 else done+20
                    if done>400:continue
                    uu,vv=(u,val)if j else(val,v)
                    ref=bi if first is None else first
                    nxt=n+int(bowl)
                    key=y,min(3,uu),min(3,vv)
                    producer0=place+dx
                    producer1=place+db
                    if bowl:
                        p=plans.get((nxt,ref))
                        if not p or p[0]>done:
                            plans[nxt,ref]=done,(prev,(b,j,bowl))
                    a1=max(0,uu-done)
                    b1=max(0,vv-done)
                    lag=done+.23*max(producer0,producer1)+.14*(a1+b1)
                    pool=new.setdefault(key,[])
                    if len(pool)>=cap*2 and pool[-1][3]<=lag:continue
                    rel=slots[:bi]+(got+1-feed,)+slots[bi+1:]
                    for po,pb,cc,_,_,_,pu,pv,_,hold,_,_,_ in pool:
                        if po<=producer0 and pb<=producer1 and cc<=done and pu<=uu and pv<=vv:
                            if max(hold)<=min(producer0,producer1)+2 or all(i<=max(h,min(producer0,producer1)+2)for i,h in zip(hold,rel)):break
                    else:
                        if pool:
                            pool[:]=[z for z in pool if not(producer0<=z[0] and producer1<=z[1] and done<=z[2] and uu<=z[6] and vv<=z[7] and (max(rel)<=min(z[0],z[1])+2 or all(i<=max(h,min(z[0],z[1])+2)for i,h in zip(rel,z[9]))))]
                        hold=tuple(r if r>min(producer0,producer1)+2 else 0 for r in rel)
                        pool.append((producer0,producer1,done,lag,x,y,uu,vv,place,hold,(prev,(b,j,bowl)),ref,nxt))
                        if len(pool)>cap*2:
                            pool.sort(key=itemgetter(3))
                            del pool[cap:]
        if not new:break
        st=[z for P in new.values()for z in sorted(P,key=itemgetter(3))[:cap]]
        totals+=len(st)
    out=[]
    for (n,first),(t,q)in sorted(plans.items(),reverse=True):
        rows=[]
        while q:q,x=q;rows.append(x)
        out.append((n,t,tuple(reversed(rows))))
    return out,totals

def makepath(k,z,feed,pattern,h):
    s,t=z[feed],z[1-feed]
    A=[];B=[]
    release={};cooks=[0,0];n=0
    for i,(b,j,plate)in enumerate(pattern):
        pick,x=walk(k,s,k.plates[0]if plate else k.onions[0])
        if not i and z[2+feed]==3:x=s;pick=()
        drop,s=walk(k,x,b)
        A.extend(pick)
        A.extend([4]*(release.get(b,0)-len(A)-len(drop)))
        A.extend(drop)
        get,y=walk(k,t,b)
        B.extend([4]*(len(A)+feed-len(B)-len(get)))
        B.extend(get)
        release[b]=len(B)+1-feed
        fill,t=walk(k,y,k.pots[j])
        if plate:
            B.extend([4]*(cooks[j]-len(B)-len(fill)))
            B.extend(fill)
            serve,t=walk(k,t,k.goals[0])
            B.extend(serve)
            if len(B)<=h:n+=1
            cooks[j]=0
        else:
            B.extend(fill)
            cooks[j]+=1
            if cooks[j]==3:cooks[j]=len(B)+20
        if len(B)>h:break
    return n,tuple(zip_longest(B,A,fillvalue=4) if feed else zip_longest(A,B,fillvalue=4))[:h]

def upgrade(k,z,path,h,opt,cap=32):
    feed=int(z[1] in k.feed)
    if z[2+feed] not in (1,3) or z[3-feed]!=1 or z[4:]!=((23,23),()):return path
    best=realized(k,z,path,h,opt)
    patterns,_=sequence(k,feed,cap)
    for n,t,plan in patterns:
        if n<=best:break
        count,q=makepath(k,z,feed,plan,h)
        if count>best and realized(k,z,q,h,opt)>best:
            best,path=count,q
    return path
if __name__=='__main__':
    from inspect_routes import *
    from baseline import avail,clean
    import time,sys
    cap=int(sys.argv[1])
    for path in sorted((D/'records').glob('handoff_*.json')):
        while avail()<1150:time.sleep(6)
        r,k,starts,moves=get(path.stem.split('_')[-1])
        t=time.perf_counter()
        feed=int(starts[0][1]in k.feed)
        patterns,nodes=sequence(k,feed,cap)
        t1=time.perf_counter()
        vs=[];base=[]
        for z,p,n in zip(starts,moves,r['orders']):
            base.append(len(n))
            for a,b in p[:2]:z,_=step(k,z,a,b)
            q=upgrade(k,z,p[2:],398,r['opt'],cap)
            vs.append(realized(k,z,q,398,r['opt']))
        print(r['m'],sum(base)/16,(sum(vs)-sum(base))/16,'ideal',patterns[0][0],min(t for n,t,q in patterns if n==patterns[0][0]),'nodes',nodes,'timing',round(t1-t,3),round(time.perf_counter()-t1,3),flush=True)
        clean()

