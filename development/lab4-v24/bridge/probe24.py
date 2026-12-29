"""Probe with real model classification and optional true-class ceiling for ablation."""
from replay24 import *
sys.path.insert(0,str(R/"build"))
from sense24 import Style,load
SIGNAL=load(R/"build/sense24.npz")
CLASS={'pg':2,'dev':4,'val':4,'cold':4,'rules':0,'fixed':2,'pgval':2}
from functools import lru_cache
@lru_cache(24)
def atlas(code):return Atlas(code)
def current(k,q,i,record,mode,flavor):
    prob=record.prob
    if flavor is not None:return flavor
    if prob[6]>.5:return 2
    if sum(prob[:3])>.52:return 0
    return 4
def resolve(k,z,i,r,t):
    s,h=z[i],z[2+i];ts=z[4];items=dict(z[5]);g=z[3-i]
    raw=[p for p,u in zip(k.pots,ts)if u>20]
    cooked=[p for p,u in zip(k.pots,ts)if u<=20]
    if h==9:return k.first[min((c for c in k.goals if s in k.dist[c]),key=lambda c:k.dist[c][s])][s]
    if h==3 and raw:
        p=min(raw,key=lambda p:k.dist[p][s]+4*ts[k.pots.index(p)])
        return k.first[p][s]
    if h==5 and cooked:
        p=min(cooked,key=lambda p:max(k.dist[p][s],ts[k.pots.index(p)]+1))
        return k.first[p][s]
    if h==1:
        src=5 if cooked else 3
        dest=(k.plates if cooked else k.onions)+tuple(c for c,a in z[5]if a==src)
        p=min((c for c in dest if s in k.dist[c]),key=lambda c:k.dist[c][s])
        return k.first[p][s]
    candidates=[c for c in k.counters if s in k.dist[c]and c not in items]
    return k.first[min(candidates,key=lambda c:k.dist[c][s])][s] if candidates else 4
def policy(k,z,i,t,r,flavor,experiment):
    side=int(z[i]//4%k.w>=k.w//2)
    h=z[2+i];ts=z[4];g=z[3-i]
    mode=current(k,z,i,r,experiment,flavor)
    if not hasattr(r,'history24'):
        r.history24=ts;r.since24=r.same24=r.held24=0;r.prev24=z;r.life24=0
    old=r.prev24
    r.held24=r.held24+1 if h==old[i+2]else 0
    r.since24=r.since24+1 if ts==r.history24 else 0
    r.same24=r.same24+1 if old[i]==z[i]and h==old[i+2]else 0
    r.history24=ts;r.prev24=z
    if t<10:return None
    if experiment.startswith('gate') and side and not hasattr(r,'used24'):
        if t<20:return None
        strong=sum(r.prob[:3])>.32 or r.prob[6]>.26
        if not hasattr(r,'seen24'):r.seen24=0
        if not strong:r.seen24+=1
        if r.since24<13 and (strong or r.seen24<8 or t>108):return None
    if experiment.startswith('robust') and side and not hasattr(r,'used24'):
        if experiment=='robust2':
            if t<=55:r.done24=getattr(r,'done24',0)+int(old[3-i]==9 and z[3-i]==1)
        if t<22:return None
        flag=r.prob[6]>.18 or sum(r.prob[:3])>.34
        r.high24=getattr(r,'high24',0)+int(flag)
        if r.since24<21 and (getattr(r,'done24',0)>=2 or t<55 or t>110 or flag or r.high24>13):return None
        r.stalled24=r.since24>=21
    if experiment=='tight' and mode==2 and side:
        if r.same24>=2 or (h==3 and max(ts)<=20 and min(ts)<=4 and g!=5):
            r.life24=6
        if min(ts)<=1 and h==1 and g!=5 and (max(ts)<=20 or r.since24>4):r.life24=6

    if not hasattr(r,'used24'):r.used24=True
    prefix='c'
    if experiment in ('abc','gate','tight'):prefix='a'if mode==2 else 'c'
    if experiment=='gate2':prefix='a'if mode==2 and not side else 'c'
    if experiment=='ac':prefix='a'if mode==2 or side else 'c'
    if experiment.startswith('robust'):
        if side:
            mode=2 if r.stalled24 else 4
        else:
            mode=2 if mode==2 else 4
        prefix='a'if mode==2 else'c'
    if experiment=='a':prefix='a'
    if experiment=='b':prefix='b'if mode!=4 else 'c'
    # Emergency routing when the partner cannot supply the missing resource.
    action=atlas(prefix+str(mode)+str(side)+'0')(z,i,t)
    if experiment!='off':
        wrong=h==3 and max(ts)<=20 or h==5 and min(ts)>20
        if r.since24>19 or wrong and r.since24>=6 and r.same24>=3:r.life24=7
        if r.life24>0:
            r.life24-=1
            u=resolve(k,z,i,r,t)
            return u
    return action
def test(data,experiment,flavor=None,trace=False):
    m=data['m'];spec=data['map'];n=data['n'];seed=data['seed'];peer=data['peer']
    k=kitchen(initial(spec,0))
    out=[]
    for i in (0,1):
        seeds=[seed+7133*l for l in range(n)]
        b=partner(peer,m,[s+2-i for s in seeds],1-i)
        obs=[initial(spec,s)for s in seeds]
        for o in obs[1::2]:o["players"].reverse()
        z=[encode(k,o)for o in obs]
        signals=[Style(SIGNAL)for s in z]
        logs=data["traces"][i*n:i*n+n];counts=[0]*n;swaps=[0]*n
        left=[(state[i]//4)%k.w<k.w//2 for state in z]
        newtr=[[] for _ in z]
        for t in range(400):
            bp=b.act_batch(obs)
            for j,q in enumerate(z):
                record=logs[j][t];r=signals[j]
                r.update(k,q,i)
                a=None
                if t and not logs[j][t-1][-1]:
                    a=policy(k,q,i,t,r,flavor,experiment)
                if a is None:
                    assert record[7-i]==bp[j] and list(q[:4])==record[:4] and list(q[4])==record[4]
                    a=record[6+i]
                else:swaps[j]+=1
                r.sent(a)
                x,y=(bp[j],a) if i else (a,bp[j])
                if trace:newtr[j].append(q+(int(x),int(y),int(record[-1]),r.prob))
                z[j],inc=step(k,q,x,y);counts[j]+=inc
                obs[j]=decode(k,z[j],t+1)
        for j,r in enumerate(data['runs'][i*n:i*n+n]):
            out.append(dict(peer=peer,old=r['score'],new=counts[j],idx=j,role=i,left=r['left'],active=r['active'],applied=swaps[j],trace=newtr[j],prob=signals[j].prob))
    return out
def main(experiment,groups,n,ceiling=False,trace=False):
    tag="probe"+experiment+("known"if ceiling else "")
    for group in groups:
        rows=[]
        for job in jobs(group,"3",n):
            start=time.time()
            data=cached(*job,None,True)
            trial=test(data,experiment,CLASS[group] if ceiling else None,trace)
            if trace:
                with gzip.open(D/f"trace-{tag}-{job[1]}.json.gz","wt")as f:json.dump(trial,f,default=int)
            for row in trial:row.pop("trace")
            rows.extend(trial)
            print(job[1],summarize(trial)[1:],round(time.time()-start,2),flush=True)
        print(group,summarize(rows),flush=True)
        save(D/f"{tag}-{group}.json",dict(archive=BASE,rows=rows))
if __name__=='__main__':main(sys.argv[1],sys.argv[2].split(','),int(sys.argv[3]),'known'in sys.argv,'trace'in sys.argv)

