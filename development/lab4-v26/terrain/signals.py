"""Inspect trajectory-level differences by early task evidence, independent of map ID."""
from bench import *
from concert26 import Member
from cmp import kind
from pressure26 import want
from collections import defaultdict
def histories():
    for j in list(range(20))+list(range(40,96)):
        n=2 if j<20 else 1
        spec=map_for(j)
        k=core.kitchen(make(j,n)[0][0])
        for key in (['learn','learn1','adjusted','coach']if j<20 else ['learn','adjusted','coach']):
            who=partner(j,key)
            p=samplefile(j,who,n,'v25')
            if not p.exists():continue
            d=read(p)
            others={}
            for tag in ('concerto26-0','duet26-1','duet26-0','tempo26-11200','freeze26-0'):
                path=samplefile(j,who,n,tag)
                if path.exists():others[tag]=read(path)['scores']
            for v,tr in enumerate(d['traces']):
                i=v//n;stats={}
                r=Member()
                previous=None
                misses=steps=back=blocked=moves=0
                for t,row in enumerate(tr[:101]):
                    if row[9]:continue
                    z=row[:6];q=z[1-i];v1=z[3-i]
                    old=r.prev
                    r.learn(k,z,i);r.last=row[6]
                    if old and old[3-i]==z[3-i]:
                        goals=want(k,v1,z[2+i],z[4])
                        if goals:
                            steps+=1
                            reducing=any(k.dist[c][q]<k.dist[c][old[1-i]]for c in goals)
                            useful_wait=any(k.dist[c][q]<=1 and c in k.pots and v1==5 for c in goals)
                            misses+=int(not reducing and not useful_wait)
                            if previous is not None and previous==q//4 and q//4!=old[1-i]//4:back+=1
                            previous=old[1-i]//4
                            blocked+=int(q//4==old[1-i]//4)
                    if t in (32,64,100):
                        def ratio(a,b):return round(a/max(b,1),3)
                        stats[t]=dict(miss=ratio(min(r.fail),r.t),intent=ratio(misses,steps),back=ratio(back,steps),still=ratio(blocked,steps),
                                      work=r.fill+r.take+r.served,onions=r.fill,dishes=r.take,plate=r.plate,objects=r.events,
                                      speed=ratio(r.ideal,r.ideal+r.excess),progress=ratio(r.moves,r.t),t=r.t)
                yield dict(j=j,map=family(j),who=who,typ=kind(who),v=v,base=d['scores'][v],stats=stats,
                           gains={tag:z[v]-d['scores'][v]for tag,z in others.items()})
def summary(data,tm):
    fields=['miss','intent','back','still','work','onions','dishes','plate','objects','speed','progress']
    for key in ('typ','who'):
        groups=defaultdict(list)
        for d in data:
            v=d['stats'].get(tm)
            if v:groups[d[key]].append([v[f]for f in fields])
        print('tag ',' '.join(fields))
        for name,x in groups.items():print(name,len(x),np.round(np.mean(x,0),3))
if __name__=='__main__':
    data=list(histories())
    Path('signals.json').write_text(json.dumps(data),encoding='utf8')
    summary(data,64)

