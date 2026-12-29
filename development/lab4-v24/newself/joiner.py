from clockplan import *
from pair22 import options
from transfer8 import edges as ordinary
import gc
def join(k,z,path,table,h,count,check=False,cap=320):
    idx,edges,layer=table
    C=canon(k,-1)
    best=count,0,()
    openq=[];seen={}
    def consider(x,t,n,p):
        nonlocal best
        state,rev=key(C,flatten(x))
        sig=state,rev,x[4],n
        if seen.get(sig,501)<=t:return
        seen[sig]=t
        j=idx.get(state)
        if j is not None:
            j+=len(idx)*int(rev)
            ta,tb=(max(0,v) if v<=20 else 0 for v in x[4])
            for num in range(best[0]-n+1,len(layer)):
                helped=False
                if num<1:continue
                for row in layer[num][j]:
                    d,l,r=row[:3]
                    end=t+max(d,l+ta,r+tb)
                    if end>h:continue
                    m=continuation(x,row)
                    v=x;got=0
                    for g,u in m:v,o=step(k,v,g,u);got+=o
                    if got>=num and n+got>best[0] and t+len(m)<=h:
                        best=n+got,t+len(m),p+m
                        helped=True
                        break
                    elif check and got<num:print('mismatch',got,num,end,t+len(m))
                if not helped:break
        if len(openq)<cap*3 and t<h-23:openq.append((x,t,n,p))
    n=0
    x=z
    for t,(a,b) in enumerate(path[:h]):
        if t==0 or 5 in path[t-1]:consider(x,t,n,path[:t])
        x,g=step(k,x,a,b)
        n+=g
    for num,(u,t,n,p) in enumerate(openq):
        if num>=cap:break
        for v,d,m in options(k,u):
            consider(v,t+len(m),n+d,p+m)
    return best
def testset(m,cap=240,profile=False,augment=None,solver=solve,prefix=25):
    import pickle
    from inspect_routes import D,get
    from baseline import mem
    r,k,starts,moves=get(m)
    p=D/'witness'/f'{m}.bin'
    g=pickle.loads(p.read_bytes())
    t=time.perf_counter()
    base=list(map(len,r['orders']))
    if augment:g=augment(k,g)
    gt=time.perf_counter()
    table=solver(k,g,max(base)+3,profile)
    done=time.perf_counter()
    results=[]
    for i,z in enumerate(starts):
        for a,b in moves[i][:prefix]:z,_=step(k,z,a,b)
        best=join(k,z,moves[i][prefix:],table,400-prefix,base[i],profile,cap=cap)
        results.append(best[0])
        if best[2]:
            v=z;total=0
            for a,b in best[2]:v,d=step(k,v,a,b);total+=d
            assert best[0]==total, (m,i,total,best[0])
    print(m,'base',np.mean(base),'improve',round(np.mean(results)-np.mean(base),4),'time',round(gt-t,3),round(done-gt,3),round(time.perf_counter()-done,3),'mem',mem(),flush=True)
    del g,table
    gc.collect()
if __name__=='__main__':
    import sys
    from baseline import avail
    for n in sys.argv[1:]:
        while avail()<1200:time.sleep(6)
        testset(int(n))

