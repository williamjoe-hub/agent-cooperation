"""Procedural training population on extra independent terrain. Use for training only."""
from lab27 import *
from relaymates import demo,imitate,terrain,Member,rl,gym24
import argparse
styles=[
 (12,96,16,56,.149,.174,.018,.994,.956,.019,.62,.00157),
 (18,96,20,48,.108,.145,.010,.995,.96,.012,.43,.00128),
 (10,96,16,64,.136,.192,.018,.989,.948,.018,.44,.00180),
 (16,96,18,64,.093,.151,.008,.992,.958,.010,.35,.00124)]
def instance(r):
    f=(4,2,4,0,2,1,4,2)[r%8]
    return 1350+5*r+f,88+(r*13+r//8)%4
def work(m,v,limit):
    spec=terrain(m)
    pre,epochs,n,w,fill,serve,shape,gamma,lamb,ent,q,lr=styles[v-88]
    cfg=dict(map=m,replicate=v,seed=492113218+v*13857+m*47561,n=n,steps=epochs,width=w,epochs=3,
             gamma=gamma,shape=shape,individual=q,entropy=ent,fill=fill,serve=serve,lr=lr,mb=800,pretrain=pre)
    cfg['lambda']=lamb
    out=D27/'partners'/f'peer_{m}_{v}'
    sig={p.name:sha(p)for p in [Path(__file__),D/'relaymates.py',*[A/s for s in ('gym24.py','gym24.cpp','coach24.cpp','ppo24.py')]]}
    if (out/'done.json').exists():
        d=read(out/'done.json');assert cfg==d['config'] and d['code']==sig and d['spec']==spec
        return
    guard(limit)
    start=time.perf_counter()
    f=gym24.features
    gym24.features=lambda grid:[j for j in f(grid)if j%26!=11]
    g=rl.gym(spec,n)
    gym24.features=f
    tr=(rl.Trainer if v in(88,90)else Member)(g,cfg);out.mkdir(parents=True,exist_ok=True)
    trace=[];history=[];models={};stats=[]
    if pre:
        x,y,stats=demo(g,v,cfg['seed'],n)
        trace=imitate(tr,x,y,pre)
        del x,y
        print('imitation',m,v,round(trace[-1],3),sum(stats),flush=True)
    initial=out/'net0.npz';tr.output(initial);models[0]=sha(initial)
    for t in range(1,epochs+1):
        if t%16==0 and available()<limit-740:guard(limit-470)
        tr.batch(t-1);h=tr.update(t-1);history.append(h)
        if t in (32,64,96):
            name=out/f'net{t}.npz';tr.output(name);models[t]=sha(name)
            row=dict(code=sig,spec=spec,config=cfg,demonstration=stats,accuracy=trace,history=history,checkpoints=models,
                seconds=round(time.perf_counter()-start,3),steps=t*n*400)
            save(out/'current.json',row)
            print('partner',m,v,t,round(float(np.mean([z['mean']for z in history[-10:]])),2),row['seconds'],flush=True)
    save(out/'done.json',row)

if __name__=='__main__':
    a,b,step,g=map(int,sys.argv[1:])
    for j in range(a,b,step):work(*instance(j),g)
