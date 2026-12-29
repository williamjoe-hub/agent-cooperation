from setup26 import *
import coord,routes10,sync12
from collections import Counter
from functools import lru_cache


def lookup(i):
    k,g=public(i)
    return k,tuple(coord.load_library(BASE/(p+'.npz')).get(g)for p in ('skills','extra10','cycle12','shortcuts24'))


def plan(k,z,libs):
    v,b,c,s=libs
    old=coord.connect(k,z,v)
    if b:old=routes10.improve(k,z,old,b)
    if c:old=sync12.improve(k,z,old,c)
    if s:old=routes10.improve(k,z,old,s)
    return old


def evaluate(i,save=True):
    power()
    k,libs=lookup(i)
    t0=time.perf_counter()
    static=PUBLIC[i]['source']=='classic'
    if static:
        valid=frozenset(y*k.w+x for x,y in PUBLIC[i]['starts'])
        pairs=[v for v in starts(k) if frozenset((v[0]//4,v[1]//4))==valid]
    else:pairs=list(starts(k))
    p=len(pairs)
    Q=np.empty((p,2),dtype=np.int16)
    A=np.full((p,400),28,dtype=np.uint8)
    R=np.full((p,36),999,dtype=np.int16)
    cache={}
    for n,z in enumerate(pairs):
        Q[n]=z[:2]
        path=plan(k,z,libs)
        code=bytes(6*a+b for a,b in path[:400])
        row=cache.get(code)
        if row is None:
            cum=[];s=z
            for j,(a,b)in enumerate(path[:400]):
                s,r=step(k,s,a,b)
                cum.extend([j+1]*r)
            row=cache[code]=tuple(cum)
        A[n,:len(code)]=np.frombuffer(code,dtype=np.uint8)
        R[n,:len(row)]=row
        if n and n%2048==0:print('progress',i,n,round(time.perf_counter()-t0,1),mem(),flush=True)
    V=(R<999).sum(axis=1)
    print('public',i,'starts',p,'mean',round(float(V.mean()),5),'counts',dict(Counter(map(int,V))),'time',round(time.perf_counter()-t0,2),'unique',len(cache),mem(),flush=True)
    if save:np.savez_compressed(WORK/f'old{i}.npz',start=Q,action=A,order=R)
    return Q,A,R

def read(i):
    with np.load(OLD/f'old{i}.npz') as v:return tuple(v[f]for f in ('start','action','order'))

if __name__=='__main__':
    print('base',check(),flush=True)
    for label in sys.argv[1:]:
        evaluate(int(label))
        clear()



