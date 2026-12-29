"""Specialized service response to partners who keep both burners stocked."""
from ppo24 import *
from functools import lru_cache
@lru_cache(10)
def books(k):return Atlas('g'+str(k)+'00')
def quick(k,z,i,t,mode):
    s,h=z[i],z[i+2];d,D,kf=k.dist,k.link,k.first
    timers=z[4];raw=[p for p,u in zip(k.pots,timers)if u>20]
    hot=[(p,u)for p,u in zip(k.pots,timers)if u<=20]
    if h==9:return kf[12][s]
    if h==5:
        waits=hot or [(p,0)for p in raw]
        target=min(waits,key=lambda x:max(d[x[0]][s],x[1]+1)+D[x[0],12]+.1*x[1])[0]
        return kf[target][s]
    if h==3:
        if raw:
            p=min(raw,key=lambda p:d[p][s]+4*timers[k.pots.index(p)])
            return kf[p][s]
        stock=dict(z[5]);targets=[c for c in k.counters if c not in stock and s in d[c]]
        return kf[min(targets,key=lambda c:d[c][s]+D[c,39])][s] if targets else 4
    if mode>=1 and raw and (not hot or min(timers)>=10):
        p=min(raw,key=lambda p:(timers[k.pots.index(p)],d[p][s]))
        reach=d[9][s]+D[9,p]
        if timers[k.pots.index(p)]>21 and reach<=5 and (not hot or reach+D[p,39]+3<=min(timers)):return kf[9][s]
    return kf[39][s]
def strict(k,z,i,t,mode):
    s,h,v=z[i],z[i+2],z[3-i]
    lo,hi=min(z[4]),max(z[4])
    # A delivery cannot be abandoned when the supplier never takes plates.
    if h==3 and hi<=20:return quick(k,z,i,t,0)
    if h==9:return k.first[12][s]
    if mode<10:return books(mode)(z,i,t)
    if h==5:return quick(k,z,i,t,0)
    if h==1 and (lo<=(6 if mode<20 else 10) or hi<=20):return k.first[39][s]
    if mode%10==0:return quick(k,z,i,t,0)
    a=books(mode%10)(z,i,t)
    if h==1 and a==5 and k.first[9][s]==5:
        if (hi<=21 or hi==22 and v==3) and lo<=20:return k.first[39][s]
    return a
def replay(data,config):
    peer=data['peer'];cm=data['map'];k=kitchen(initial(cm,99));n=data['n']
    seed=data['seed'];out=[]
    for i in (0,1):
        ids=[j for j,r in enumerate(data['runs'][n*i:n*i+n])if r['left']]
        base=[data['runs'][n*i+j]for j in ids]
        log=[data['traces'][n*i+j]for j in ids]
        ss=[seed+7919*j+791*3 for j in ids]
        obs=[initial(cm,s)for s in ss]
        for j,row in enumerate(obs):
            if ids[j]%2:row['players'].reverse()
        b=Actor(3,peer,[s+2-i for s in ss],1-i)
        z=[encode(k,q)for q in obs];count=[0]*len(ids)
        mode,start=config
        for t in range(400):
            bp=b.act_batch(obs)
            for j,q in enumerate(z):
                rec=log[j][t]
                if t<max(start,base[j]['active']):
                    assert rec[7-i]==bp[j] and tuple(rec[:4])==q[:4]
                    u=rec[6+i]
                elif mode<5:u=quick(k,q,i,t,mode)
                else:u=strict(k,q,i,t,mode)
                x,y=(bp[j],u)if i else(u,bp[j])
                z[j],inc=step(k,q,x,y);count[j]+=inc
                obs[j]=decode(k,z[j],t+1)
        for j,r in enumerate(base):
            out.append(dict(peer=peer,idx=ids[j],role=i,left=True,old=r['score'],new=count[j]))
    return out
if __name__=='__main__':
    for config in [(int(a),int(b))for a in sys.argv[1].split(',')for b in sys.argv[2].split(',')]:
        results=[]
        for rid in sys.argv[3].split(','):
            p=[]
            for e in sys.argv[4].split(','):
                name=f'scratch-{rid}-{e}'
                data=duel(name,None)
                p.extend(replay(data,config))
            results.extend(p)
            print(config,rid,summarize(p+[dict(old=0,new=0,left=False)])[1],flush=True)
        print('aggregate',config,summarize(results+[dict(old=0,new=0,left=False)])[1],flush=True)
        save(D/f'feed-{config[0]}-{config[1]}.json',results)

