"""Replay V17 with old PG partners. Account for time and bottlenecks on the public multiroom kitchen."""
from lab18 import *
from submission import Agent
import play18,usher18
BASE=play18.choose
def attempt(e,obs,old):
    a=BASE(e,obs,old)
    r=e.journal18
    if r.n<12 or r.error()<.165:return a
    b=usher18.passby(e.k,encode(e.k,obs),e.role,obs['step'],r,mode)
    if b is not None and b!=a:
        r.life=0
        r.last=b
        e.response.reset_motion()
        e.exchange.clear()
        return b
    return a
play18.choose=attempt
from dynamics import initial,encode,decode,step
from core import kitchen
from collections import Counter
sys.path.insert(0,str(P12/'build/drift12'))
import fixed
def replay(job):
    global mode
    trial,mode=job
    log=['','trial-','outside-','blind-'][(trial+1)//2]
    folder=D/'validation' if trial==0 else P17/'build/validation'
    data=read(folder/(f'{log}v17.json'))
    r=next(r for r in data['rows' if trial else 'raw'] if r['idx']==9 and r.get('trial',0)==trial)
    fixed.D=folder
    if trial:fixed.D/=f'trial{trial}'
    rows=[]
    a=Agent(R/'src')
    for i in (0,1):
        seeds=[r['seed']+900+j for j in range(24)]
        a.reset([s+i+1 for s in seeds],i)
        b=fixed.Fixed('adjusted',9,[s+2-i for s in seeds],1-i)
        obs=[initial(public()[9],s) for s in seeds]
        for o in obs[1::2]:o['players'].reverse()
        k=kitchen(obs[0]);z=[encode(k,o)for o in obs]
        hist=[Counter()for o in obs];stall=[Counter()for o in obs]
        for t in range(400):
            y=a.act_batch(obs);w=b.act_batch(obs)
            for j,u in enumerate(z):
                v,d=step(k,u,*((w[j],y[j])if i else(y[j],w[j])))
                rec=hist[j];rec['orders']+=d
                rec['both_empty']+=int(u[4]==(23,23))
                rec['ready']+=min(u[4])==0;rec['full']+=max(u[4])<=20
                rec['jam']+=int(v[i]!=k.moves[u[i]][y[j]]or v[1-i]!=k.moves[u[1-i]][w[j]])
                for tag,h in (('a',i),('p',1-i)):
                    rec[tag+str(u[h+2])]+=1
                    rec[tag+'load']+=u[h+2]==3 and v[h+2]==1 and v[5]==u[5]
                    rec[tag+'drop']+=u[h+2]==3 and v[h+2]==1 and v[5]!=u[5]
                    rec[tag+'take']+=u[h+2]==1 and v[h+2]==3 and v[5]!=u[5]
                    rec[tag+'plate']+=u[h+2]==5 and v[h+2]==9
                    rec[tag+'serve']+=u[h+2]==9 and v[h+2]==1 and d
                for h in [0,1]:rec['pot'+str(h)]+=u[4][h]==0 and v[4][h]==23
                stall[j][u[i]//4,u[1-i]//4,u[i+2],u[3-i],u[4]]+=1
                z[j]=v;obs[j]=decode(k,v,t+1)

        for j,h in enumerate(hist):
            rows.append(dict(trial=trial,role=i,index=j,events=h,states=stall[j].most_common(3)))
    y=[v['events']['orders']for v in rows]
    if trial==0:ref=read(D/'fault0.json')
    else:ref=read(D/'tmp'/('archive%d-61-spatial9-3600-league9-4000.json'%trial))
    base=[v['events']['orders']for v in ref]
    print(trial,mode,sum(base),sum(y),sum(y)-sum(base),base.count(0),y.count(0),flush=True)
    return y
if __name__=='__main__':
    with ProcessPoolExecutor(4)as pool:
        y=list(pool.map(replay,[(trial,m)for trial in [0,1,3,6] for m in (1,3,5,7)]))
    save(D/'exits.json',y)
