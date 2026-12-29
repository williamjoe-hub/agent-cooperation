"""Additional anonymous partners. Only used as simulated teammates, never deployed or loaded in submitted code."""
from lab27 import *
from relaymates import demo,imitate,terrain,Member,rl,gym24
import argparse
styles=[
 # demo, length, vector environments, width, fill, serve, shaping, gamma, lambda, entropy, self, learning rate
 (0,448,16,64,.18,.22,.037,.988,.945,.017,.70,.00184),
 (3,320,16,64,.108,.13,.011,.995,.96,.012,.42,.00144),
 (0,384,20,48,.09,.12,.019,.984,.93,.010,.52,.00220),
 (6,256,20,72,.122,.21,.006,.992,.96,.009,.27,.00112)]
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
    for t in range(1,epochs+1):
        if t%16==0 and available()<limit-740:guard(limit-470)
        tr.batch(t-1);h=tr.update(t-1);history.append(h)
        if t in (epochs//2,epochs):
            name=out/f'net{t}.npz';tr.output(name);models[t]=sha(name)
            row=dict(code=sig,spec=spec,config=cfg,demonstration=stats,accuracy=trace,history=history,checkpoints=models,
                seconds=round(time.perf_counter()-start,3),steps=t*n*400)
            save(out/'current.json',row)
            print('partner',m,v,t,round(float(np.mean([z['mean']for z in history[-10:]])),2),row['seconds'],flush=True)
    save(out/'done.json',row)
if __name__=='__main__':
    c=argparse.ArgumentParser()
    c.add_argument('v',type=int);c.add_argument('maps',nargs='+',type=int)
    c.add_argument('--guard',type=int,default=4300)
    a=c.parse_args()
    for m in a.maps:work(m,a.v,a.guard)
