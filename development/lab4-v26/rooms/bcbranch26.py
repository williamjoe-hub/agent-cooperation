from fitgate26 import data,TICKS
from b26 import *
from port26 import Port
from galley26 import Galley
from sprout25 import load
from probe26 import path,get as trace
from compass26 import Compass
def run(name,seed,prefix,times,model,net):
    k=kitchen(initial(public()[9],seed[0]));n=len(seed);base=prefix[:,:,10].sum(1)
    score=base.copy()
    for i in (0,1):
        sel=[j for j in range(n)if times[i*n+j]<400]
        if not sel:continue
        starts=[seed[j]for j in sel]
        idx=np.array(sel)+i*n
        cut=times[idx]
        peer=local26(name,9,[s+2-i for s in starts],1-i)
        obs=[initial(public()[9],s)for s in starts]
        for q,t in enumerate(sel):
            if t%2:obs[q]['players'].reverse()
        z=[encode(k,o)for o in obs]
        a=[model(k,s,i)for s in z]
        score[idx]=0
        for t in range(400):
            b=peer.act_batch(obs)
            for j,(s,v,id_)in enumerate(zip(z,b,idx)):
                if t<cut[j]:
                    row=prefix[id_,t]
                    u=int(row[6])
                    assert row[7]==v,(name,t,id_,v,row[7])
                else:u=a[j].pick_task(s,t,net)
                y,r=step(k,s,*((v,u)if i else(u,v)))
                score[id_]+=r
                a[j].note(y,u,t+1)
                z[j]=y;obs[j]=decode(k,y,t+1)
    return base,score
if __name__=='__main__':
    guard(4200)
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('epoch',type=int);p.add_argument('--at',type=int,default=16)
    p.add_argument('--peer',nargs='+',default=bcset)
    cfg=p.parse_args()
    model=Galley if cfg.name=='tee'else Port
    net=load(W/'act'/cfg.name/f'net{cfg.epoch}.npz')
    if cfg.name=='thyme':
        from traffic26 import Forecast
        model=Forecast
    out=W/'studies'/'bc'/f'{cfg.name}_{cfg.epoch}_{cfg.at}'
    allrows=[]
    for n in cfg.peer:
        dst=out/f'{n}.json'
        if not dst.exists():
            if available()<4200:guard(4200)
            cpu=time.process_time()
            d=read(path('base',9,n,'dev'));x=trace('base',9,n,'dev')
            base,score=run(n,d['seeds'],x,np.full(len(x),cfg.at,int),model,net)
            save(dst,dict(name=n,b=base.tolist(),y=score.tolist(),cpu=time.process_time()-cpu))
        r=read(dst);allrows.append(r)
        print(n,round(np.mean(r['b']),3),round(np.mean(r['y']),3),round(np.mean(r['y'])-np.mean(r['b']),3),round(r['cpu'],2),flush=True)
    print('all',round(np.mean([q['b']for q in allrows]),3),round(np.mean([q['y']for q in allrows]),3))


