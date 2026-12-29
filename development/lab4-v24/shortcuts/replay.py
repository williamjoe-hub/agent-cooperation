from make import *
from functools import lru_cache
import itertools,collections
sys.path.insert(0,str(R/'base'))
import coord,dynamics,core
sys.setrecursionlimit(10000)

def env(m):
    return core.kitchen(dynamics.initial(M[m],0))
def extract(data):
    n,t,f,*events=data.split()
    return int(n),int(t),int(f),[tuple(map(int,z.split(','))) for z in events]
def readtrail(path):
    return extract(Path(path).read_text().splitlines()[-1])

def makeplan(m,data,starts=None,delay=0,override=None):
    k=env(m)
    n,end,f,events=data
    if override!=None:f=override
    if f==-1:f=0
    bytick=[{} for _ in range(end+delay+1)]
    first=[None,None]
    for t,i,p in events:
        i ^= f
        bytick[t+delay][i]=p
        if first[i] is None:first[i]=(t+delay,p)
    target=[None]*len(bytick)
    nxt=[(999,None)]*2
    for t in reversed(range(1,len(bytick))):
        for i,q in bytick[t].items():nxt[i]=(t,q)
        target[t]=tuple(nxt)
    @lru_cache(None)
    def actions(s,t,i):
        e,q=target[t][i]
        if e==t:return ((5,s),) if s==q else ()
        d=coord.distance(k,q)if q is not None else None
        if d is not None and d.get(s,999)>e-t:return ()
        return tuple((a,u)for _,a,u in sorted((d.get(u,0)if d else 0,a,u) for a,u in enumerate(k.moves[s][:5])if d is None or d.get(u,999)<e-t))
    @lru_cache(None)
    def dfs(t,s,u):
        if t==len(bytick):return ()
        for a,r in actions(s,t,0):
            for b,v in actions(u,t,1):
                if r//4==v//4 or r//4==u//4 and v//4==s//4:continue
                more=dfs(t+1,r,v)
                if more is not None:return ((a,b),)+more
        return None
    def options(i):
        e,q=first[i]or(999,None)
        if q is None:return sorted(k.moves)
        d=coord.distance(k,q)
        return sorted((x for x in d if d[x]<e),key=lambda x:(d[x],x))
    if starts is None:starts=itertools.product(options(0),options(1))
    for s,u in starts:
        if s//4==u//4:continue
        z=(s,u,1,1,(23,)*len(k.pots),())
        plan=dfs(1,s,u)
        if plan is None:continue
        ds=[];state=z
        for t,ab in enumerate(plan,1):
            vel,r=dynamics.step(k,state,*ab)
            if r:ds.extend([t]*r)
            for i,req in bytick[t].items():
                if vel[i+2]==state[i+2]:
                    raise ValueError(('invalid hand',t,i,req,state,vel))
            state=vel
        assert len(ds)==n and ds[-1]==end+delay,(n,end+delay,ds)
        dfs.cache_clear()
        return (s,u),tuple(ds),plan
    dfs.cache_clear()
    return None
def packed(m,entry):
    (a,b),d,p=entry
    return f'{len(d)} {len(p)} {a} {b} '+''.join(str(x) for ab in p for x in ab)
def unpacked(m,data):
    n,t,s,u,b=data.split()
    k=env(m);d=[]
    z=(int(s),int(u),1,1,(23,23),())
    p=tuple((int(b[2*j]),int(b[2*j+1]))for j in range(int(t)))
    events=[]
    for j,ab in enumerate(p,1):
        w,r=dynamics.step(k,z,*ab)
        for i in range(2):
            if w[2+i]!=z[2+i]:events.append((j,i,z[i]))
        if r:d.extend([j]*r)
        z=w
    assert len(d)==int(n) and d[-1]==int(t)
    return ((int(s),int(u)),tuple(d),p),(int(n),int(t),0,events)
if __name__=='__main__':
    m=int(sys.argv[1])
    for p in sys.argv[2:]:
        data=readtrail(p)
        for f in [0,1]if data[2]==-1 else[data[2]]:
            try:
                entry=makeplan(m,data,override=f)
                print(p,f,entry and (entry[0],entry[1]))
                if entry:
                    Path('v_'+str(m)+'_'+Path(p).stem+'_'+str(f)+'.txt').write_text(packed(m,entry)+'\n')
            except ValueError as e:print(p,f,e)

