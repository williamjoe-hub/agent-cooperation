"""Matched transition checks on visible states, with fresh planner caches for each version."""
from lab24 import *
from core import kitchen
from dynamics import initial,encode,step,decode
from fitstyle24 import stream
import gc,importlib
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    a=importlib.util.module_from_spec(spec)
    sys.modules[name]=a
    spec.loader.exec_module(a)
    return a
def modules(folder):
    cross=load('cross',folder/'cross.py')
    rob=load('robust',folder/'robust.py')
    return cross,rob
def scenes(count):
    rng=random.Random(26499176)
    for spec in [*public(),*(generate(f,s)for s in (801052,801053)for f in FAMILIES)]:
        print(spec['id'],flush=True)
        start=initial(spec,14509);k=kitchen(start);z=encode(k,start)
        yield k,[(encode(k,initial(spec,14509+t)),t)for t in range(2)]+list(shift(k,z,rng,count))
def shift(k,z,rng,count):
    from cross import predict
    for j in range(1,count):
        a,b=[rng.randrange(6) if rng.random()<.23 else predict(k,z,v,v)for v in range(2)]
        z,r=step(k,z,a,b)
        if j%3==0:yield z,j
def logic(k,states,ref):
    c,r=ref
    memo=[]
    t=time.process_time()
    for z,j in states:
        memo.append(c.potential(z))
        for i in (0,1):
            for s in range(7):
                memo.append(r.intent(k,z,i,s))
        for i in (0,1):
            style=(i+j)%8
            goals=c.Cross.options17(k,i,True,z) or (None,)
            for g in goals:
                memo.append(r.Planner.walk(k,i,style,True,z,g,1+j%22))
        if j%3==0:
            h=27+j%80
            memo.append(r.plan(k,j%2,z,j%7,h,67,8,True))
            memo.append(c.cached_search(k,j%2,j%3,z,h,54,6,.026,.003,.84,True))
    return memo,time.process_time()-t
if __name__=='__main__':
    old=modules(R/'base')
    new=modules(D/'hurry')
    scan=[]
    for k,cases in scenes(230):
        t,u=logic(k,cases,old)
        x,v=logic(k,cases,new)
        if x!=t:
            idx=next(i for i,(l,r) in enumerate(zip(x,t))if l!=r)
            raise AssertionError((idx,x[idx],t[idx]))
        print(len(t),'equal',round(u,2),round(v,2),flush=True)
        scan.append([len(t),u,v])
    print(np.sum(scan,0))
    save(D/'hurry/checked.json',dict(scan=scan,code={f.stem:sha(f)for f in (D/'hurry').glob('*.py')},test=sha(__file__)))


