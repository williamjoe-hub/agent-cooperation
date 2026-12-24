"""Replay V17 with old PG partners. Account for time and bottlenecks on the public multiroom kitchen."""
from lab18 import *
from submission import Agent
from dynamics import initial,encode,decode,step
from core import kitchen
from collections import Counter
sys.path.insert(0,str(P12/'build/drift12'))
import fixed
def replay(trial):
    log=['','trial-','outside-','blind-'][(trial+1)//2]
    data=read(P17/'build/validation'/f'{log}v17.json')
    r=next(r for r in data['rows' if trial else 'raw'] if r['idx']==9 and r.get('trial',0)==trial)
    fixed.D=P17/'build/validation'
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
        assert [c['orders'] for c in hist]==r['rows'][i]['orders']
        for j,h in enumerate(hist):
            rows.append(dict(trial=trial,role=i,index=j,events=h,states=stall[j].most_common(3)))
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(6)as pool:rows=sum(pool.map(replay,range(7)),[])
    save(D/'symptoms.json',rows)
    for k in range(7):
        group=[z['events'] for z in rows if z['trial']==k]
        print(k,{key:round(sum(u[key] for u in group)/len(group),2) for key in group[0]})
        z=min([v for v in rows if v['trial']==k],key=lambda v:v['events']['orders'])
        print(z['states'])
