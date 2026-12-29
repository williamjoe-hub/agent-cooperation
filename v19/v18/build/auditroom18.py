"""Replay V17 with old PG partners. Account for time and bottlenecks on the public multiroom kitchen."""
from lab18 import *
from test18 import Agent,Episode,tasks18
from dynamics import initial,encode,decode,step
from core import kitchen
from collections import Counter
sys.path.insert(0,str(P12/'build/drift12'))
import fixed
def replay(job):
    trial,c=job
    log=['','trial-','outside-','blind-'][(trial+1)//2]
    data=read(P17/'build/validation'/f'{log}v17.json')
    r=next(r for r in data['rows' if trial else 'raw'] if r['idx']==9 and r.get('trial',0)==trial)
    fixed.D=P17/'build/validation'
    if trial:fixed.D/=f'trial{trial}'
    rows=[]
    Episode.skip=False
    Episode.grade=c[0]
    Episode.params=tuple(tasks18.weights(np.fromfile(D/'train'/(v+'.raw'),'f'))for v in c[1:])
    a=Agent(R/'base')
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
        if not c[0]:assert [h['orders'] for h in hist]==r['rows'][i]['orders']
        for j,h in enumerate(hist):
            rows.append(dict(trial=trial,role=i,index=j,events=h,states=stall[j].most_common(3)))
    ref=sum(sum(u['orders']) for u in r['rows'])
    val=sum(u['events']['orders']for u in rows)
    print(trial,c,ref,val,val-ref,flush=True)
    save(D/'tmp'/('archive%s-'%trial+'-'.join(map(str,c))+'.json'),rows)
    return (ref,val)
if __name__=='__main__':
    configs=[(int(arg.split(':')[0]),*arg.split(':')[1:]) for arg in sys.argv[2:]]
    with ProcessPoolExecutor(int(sys.argv[1]))as pool:
        rr=np.array(list(pool.map(replay,[(i,v) for v in configs for i in range(7)]))).reshape(len(configs),7,2)
    for v,stats in zip(configs,rr):
        print(v,stats.sum(0),np.diff(stats.sum(0)),np.diff(stats).ravel())
