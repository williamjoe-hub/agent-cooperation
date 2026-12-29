from baseline import D, FAM, maps, mem, avail, clean
from inspect_routes import get
from transfer8 import realized
from dynamics import step
import cook24 as default
from pathlib import Path
import time, pickle, numpy as np, json, sys, gc, importlib
def replay(m,policy,basefile=None,verbose=False,cap=7,prefix=26):
    r,k,starts,moves=get(m)
    p=D/'witness'/f'{m}.bin'
    base=np.array(list(map(len,r['orders'])))
    original=[moves[i][:lim] for i,lim in enumerate(r['len'])]
    initial=policy.skeleton
    policy.stage.cache_clear()
    if basefile is None:
        policy.skeleton=lambda k:pickle.loads(p.read_bytes())
    plans=list(original);states=list(starts)
    total0=time.perf_counter()
    revised=[[]for _ in starts]
    timing=[]; changed=[]
    for t in range(max(policy.STEPS)+1):
        if t in policy.STEPS:
            st=time.perf_counter()
            stage=policy.STEPS[t]
            out=policy.stage(k,stage)
            if out is not None and stage>=4:
                kernel,layers=out
                if stage==4 and verbose:print('size',len(kernel[0]),len(kernel[2]),'timing',timing)
                if t>=prefix and len(layers)>5*(stage-4):
                    for i in range(len(plans)):
                        path=plans[i]
                        if t>=len(path):continue
                        alt=policy.splice(k,states[i],path[t:],400-t,r['opt'],kernel,layers)
                        if path[t:]!=alt:
                            revised[i].append(t)
                            plans[i]=path[:t]+alt
            timing.append(round(time.perf_counter()-st,4))
            if verbose:print('stage',t,timing[-1],mem(),flush=True)
        for i,q in enumerate(plans):
            states[i],_=step(k,states[i],*q[t])
    vals=np.array([realized(k,z,p,400,r['opt'])for z,p in zip(starts,plans)])
    delta=vals-base
    assert delta.min()>=0,(m,delta)
    total=round(time.perf_counter()-total0,3)
    print(m,r['f'],'base',float(base.mean()),'gain',float(delta.mean()),'steps',timing,'total',total,'memory',mem(),flush=True)
    policy.skeleton=initial
    policy.stage.cache_clear()
    return dict(m=m,f=r['f'],base=base.tolist(),score=vals.tolist(),d=delta.tolist(),gs=float(delta.mean()),steps=timing,wall=total,changed=revised)
if __name__=='__main__':
    name=sys.argv[1]
    mod=importlib.import_module(name)
    results=[]
    for arg in sys.argv[2:]:
        files=sorted((D/'witness').glob(arg+'*.bin'))
        for p in files:
            while avail()<1150:time.sleep(8)
            results.append(replay(int(p.stem),mod,verbose=len(files)==1))
            clean()
            gc.collect()
            (D/(name+'-'+sys.argv[2]+'-metrics.json')).write_text(json.dumps(results))
    for f in FAM:
        gains=[r['gs'] for r in results if r['f']==f]
        if gains:print(f,len(gains),round(float(np.mean(gains)),5),round(float(np.sum(gains))*16,1))

