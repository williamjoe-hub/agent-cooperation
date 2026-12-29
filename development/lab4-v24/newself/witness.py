from collections import Counter
from functools import lru_cache
from compose19 import tables, key, canon
from transfer8 import eligible
def flatten(z):
    a,b=z[4]
    if a<=20 or b<=20:return z[:4]+((a if a>20 else 0,b if b>20 else 0),z[5])
    return z
def stripped(k):
    C=canon(k,-1)
    graph={}
    for ids,links,times,choice,end in tables(k):
        if len(choice)<2:continue
        nodes=[key(C,flatten(z))for z in ids]
        for row,(lo,hi) in enumerate(zip(choice.ptr,choice.ptr[1:]+[len(links)])):
            a,left=nodes[row]
            row=graph.setdefault(a,{})
            for e in range(lo,hi):
                j,inc,p,*tg=links[e]
                if not p:continue
                if j>=len(nodes):
                    if e not in getattr(choice,'missing',{}):continue
                    b,right=key(C,flatten(choice.missing[e]))
                else:b,right=nodes[j]
                w=bool(tg and tg[0])^left^right
                if (b,w) in row and len(row[b,w][1])<=len(p):continue
                if left:p=tuple((v,u)for u,v in p)
                row[b,w]=inc,p
    return graph
if __name__=='__main__':
    import time,pickle
    from inspect_routes import *
    from baseline import mem,avail,clean
    path=D/'witness'
    path.mkdir(exist_ok=True)
    for fam in FAM[:4]:
        for fn in sorted((D/'records').glob(fam+'*.json')):
            m=int(fn.stem.split('_')[-1])
            out=path/f'{m}.bin'
            if out.exists():continue
            while avail()<1150:time.sleep(8)
            r,k,starts,moves=get(m)
            t=time.perf_counter()
            g=stripped(k)
            count=Counter(sum(v==0 for v in u[4])for u in g)
            E=sum(len(x) for x in g.values())
            with out.open('wb') as f:pickle.dump(g,f,protocol=4)
            print(m,len(g),E,list(sorted(count.items())),round(time.perf_counter()-t,2),mem(),avail(),flush=True)
            del g,k
            clean()
            if mem()[0]>415:break

