"""Reserve a short passing bay when two loaded paths run into one another."""
from functools import lru_cache
from dynamics import encode
from work13 import area,enact
import crossing24 as base
MODE=0

class Log(base.Log):
    def __init__(self):
        super().__init__()
        self.pressure=self.swap=self.back=self.gap=self.stop=0
        self.intent=None
        self.commit=[]
        self.reserve=None
        self.delta=False
    def see(self,k,z,i):
        old=self.prev
        super().see(k,z,i)
        if old is None:return
        self.stop=max(0,self.stop-1)
        j=1-i
        x,y=z[i]//4,z[j]//4
        wanted=k.moves[old[i]][self.a]//4
        opposing=self.clash and wanted==old[j]//4
        self.swap=self.swap+1 if opposing else 0
        self.pressure=max(0,self.pressure+2 if opposing else self.pressure-1)
        self.back=self.back+1 if opposing and k.moves[old[j]][z[j]%4]//4==x else 0
        if old[2:4]!=z[2:4]:
            self.pressure=0
            self.commit.clear()
            self.reserve=None
            self.intent=None
            self.gap=0
        else:self.gap+=1

def suitable(k,z,i,log):
    if log.stop or log.n<12 or log.stable and log.flat<34:return False
    s,q,h,v=z[i],z[1-i],z[i+2],z[3-i]
    if h==9 and v!=9 and log.flat<24:return False
    if v==1 and h!=1 and log.gap<12:return False
    m=MODE%10
    if m==0:return log.swap>=2 and log.gap>=5
    if m==1:return log.swap>=1 and log.gap>=4
    if m==2:return log.pressure>=3 and log.flat>=9
    if m==3:return log.back>=1 and log.gap>=6
    if m==4:return log.swap>=2 and log.flat>=13
    if m==5:return log.swap>=3 and log.gap>=8
    return False

def mate_sites(k,z,i):
    s,q,h,v,t,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    if v==9:return list(k.goals)
    if v==3:
        rows=[(k.dist[p][q]+2.2*(u-21),p)for p,u in zip(k.pots,t)if u>20]
    elif v==5:
        rows=[(k.dist[p][q]+.7*u,p)for p,u in zip(k.pots,t)if u<=20]
    else:
        rows=[]
        for c,w in it:
            if w==9:rows.append((-18+k.dist[c][q],c))
        if max(t)>20:rows.append((k.dist[k.onions[0]][q],k.onions[0]))
        if min(t)<=20 and h!=5:rows.append((k.dist[k.plates[0]][q]-5+.35*min(t),k.plates[0]))
    return [c for v,c in sorted(rows)]

@lru_cache(4096)
def transit(k,pose,dest):
    row=[pose//4]
    for _ in range(10):
        a=k.first[dest][pose]
        if a>=4:break
        pose=k.moves[pose][a]
        x=pose//4
        if x==row[-1]:break
        row.append(x)
    return tuple(row)

def sidestep(k,z,i,log):
    x,y=z[i]//4,z[1-i]//4
    goals=mate_sites(k,z,i)
    if not goals:return
    paths=[]
    for goal in goals:
        course=transit(k,z[1-i],goal)
        if len(course)>1 and course[1]==x:paths.append(course)
    if not paths:return
    route=paths[0]
    if len(route)==2 and MODE//10==0:return
    mask=set(route)
    alt=set(c for pat in paths[1:]for c in pat[:5])
    mine=base.pick(k,z,i,log,-1)
    dest=mine[0]if mine else None
    queue=[(z[i],[])]
    seen={y,x}
    opts=[]
    for pose,path in queue:
        u=pose//4
        if u not in mask:
            degree=sum(p//4!=u for p in k.moves[pose][:4])
            price=(len(path)+1.35*(u in alt)-.24*degree+.33*log.slots.get((u,y),0))
            if dest is not None:
                price+=.32*(k.dist[dest][pose]-k.dist[dest][z[i]])
            opts.append((price,u,path))
            continue
        if len(path)>=5:continue
        for a,p in enumerate(k.moves[pose][:4]):
            v=p//4
            if v in seen:continue
            seen.add(v)
            queue.append((p,path+[(u,a)]))
    if not opts:return
    _,end,path=min(opts)
    if not path:return
    before=path[-1][0]
    wait=min(7,max(2,len(path)+2))
    log.reserve=end,route[:route.index(before)+1],wait
    log.commit=list(reversed(path))
    log.stop=len(path)+wait+6
    log.pressure=0

def extra(k,z,i,horizon,log):
    if area(k)not in(1,2,3)or horizon<9:return
    if not log.commit and not log.reserve and suitable(k,z,i,log):
        sidestep(k,z,i,log)
    if log.commit:
        x,a=log.commit.pop()
        if z[i]//4==x and k.moves[z[i]][a]//4!=z[1-i]//4:
            return a
        log.commit.clear()
        log.reserve=None
    if log.reserve:
        end,route,wait=log.reserve
        if end==z[i]//4 and wait and z[1-i]//4 in route:
            log.reserve=end,route,wait-1
            return 4
        log.reserve=None

def response(k,z,i,h,l):
    a=base.response(k,z,i,h,l)
    b=extra(k,z,i,h,l)
    l.delta=b is not None
    return b if l.delta else a

def choose(e,obs,old):
    if area(e.k)not in (1,2,3):return old(e,obs)
    if not hasattr(e,'courtesy24'):e.courtesy24=Log()
    log=e.courtesy24
    a=response(e.k,encode(e.k,obs),e.role,obs['remaining'],log)
    log.a=old(e,obs) if a is None else enact(e,a)
    return log.a

