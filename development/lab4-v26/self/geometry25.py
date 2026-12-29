"""Build a small movement alphabet and visible-state queries for offline search."""
from setup26 import *
from old_public import lookup,read
import argparse
H={1:0,3:1,5:2,9:3}
SHIFT="opS"
def shelves(layout):
    if not layout or layout=='-':return []
    result=[]
    for entry in layout.split(','):
        pos,items=entry[:2],entry[2:]
        # o/p/s use the first counter in a chain. Uppercase denotes a second pass.
        result.append((tuple(map(int,pos)),items))
    return result

def move_book(k,layout):
    locations=[];types=[];places=[];pose=[]
    for g,sites in enumerate((k.onions,k.plates,k.goals,k.pots[:1],k.pots[1:])):
        for v in sites:
            locations.append((v,g))
    props=[]
    for j,((nx,ny),items)in enumerate(layout):
        v=ny*k.w+nx
        assert v in k.counters,(v,k.counters)
        locations.append((v,j+5))
        props.append([1 if c in items else 2 if c.upper()in items else 0 for c in 'ops'])
    for v,typ in locations:
        for s,d in k.dist[v].items():
            if d==1:
                pose.append(s);types.append(typ);places.append(v)
    act=len(pose)
    table={x:i for i,x in enumerate(pose)}
    for x in sorted(k.floor):
        hidden=[s for s in range(4*x,4*x+4)if s not in table]
        if hidden:
            for s in hidden:table[s]=len(pose)
            pose.append(hidden[0])
    return pose,types,places,table,props,locations

def descriptor(z,info,k):
    pose,types,places,table,props,locations=info
    s0,s1,a,b,timers,stock=z
    storage=0
    indexes=[p for p,g in locations if g>=5]
    for c,h in stock:
        if c not in indexes:return None
        j=indexes.index(c)
        if not props[j][H[h]-1]:return None
        storage|=H[h]<<(2*j)
    u,v=[t+1 if t<=20 else t for t in timers]+[23]*(2-len(timers))
    return table[s0],table[s1],H[a],H[b],u,v,storage

def base_positions(m,mode,goal,ticks,info,k):
    refs=[];entries={};keys=[];real=[]
    def add(z,h,n):
        key=descriptor(z,info,k)
        if key is None:return -1
        r=key+(h,n)
        i=entries.get(r)
        if i is None:
            i=entries[r]=len(keys);keys.append(r);real.append(z)
        return i
    if mode=='skill':
        _,libs=lookup(m)
        profile=next(row for row in reversed(libs)if row)
        for target,orders,moves in profile:
            z=tuple(p if p>=0 else -4*p for p in target)+(1,1,(23,)*len(k.pots),())
            add(z,400,goal)
    elif mode=='open':
        for pos in starts(k):add(pos,400,goal)
    elif mode=='known':
        Q,A,R=read(m)
        max_t=max(ticks)
        for i,(s,t) in enumerate(Q.tolist()):
            if R[i,goal-1]<=400:continue
            z=(s,t,1,1,(23,)*len(k.pots),())
            n=goal
            states=[]
            for dt in range(max_t+1):
                if dt in ticks:
                    j=add(z,400-dt,n)
                    if j>=0:states.append((dt,j))
                if dt==max_t:break
                x,d=step(k,z,*divmod(int(A[i,dt]),6))
                z=x;n-=d
            refs.append((i,states))
    else:raise KeyError(mode)
    return keys,refs,real

def write_problem(path,k,layout,queries,food=2,dishes=2,early=23,lag=50,limit=4,orientation=None):
    info=move_book(k,layout)
    pose,types,places,table,props,locations=info
    active=[k.plates[0]]
    active.extend(v for (v,g) in locations if g>=5 and props[g-5][1])
    bounds=[min(19,min(k.link[v,p]for v in active+list(k.plates[1:])))for p in k.pots]+[0]*(2-len(k.pots))
    with open(str(path),'w',encoding='ascii')as f:
        print(len(pose),len(types),file=f)
        for s in pose:print(s,*(table[t]for t in k.moves[s][:5]),file=f)
        for typ,place in zip(types,places):print(typ,place,file=f)
        print(len(layout),len(k.pots),food,dishes,early,lag,*bounds,limit,file=f)
        for row in props:print(*row,file=f)
        for s,typ,place in zip(pose,types,places):
            mask=0
            if typ>=5:
                for i,v in enumerate(props[typ-5]):
                    if v:mask|=1<<(i+1)
            drop,take=mask,mask
            if orientation and mask:drop,take=orientation(k,s,place,mask)
            print(drop,take,file=f)
        print(len(queries),file=f)
        for row in queries:print(*row,file=f)

def run(name,m,mode,goal,setting,ticks,food=2,dishes=2,early=23,lag=50,limit=4,filter=False):
    t0=time.perf_counter()
    k,_=public(m);layout=shelves(setting)
    info=move_book(k,layout)
    queries,refs,real=base_positions(m,mode,goal,ticks,info,k)
    def orient(k,s,c,mask):
        x=s//4%k.w
        if m==7:
            if c==49:return (mask if x<4 else 0),(mask if x>4 else 0)
            if c==31:
                return ((mask&4) if x<=3 else (mask&8)if x==4 else 0),((mask&8)if x>=5 else (mask&4)if x==4 else 0)
        if m==9:return (mask if x<c%k.w else 0),(mask if x>c%k.w else 0)
        return mask,mask
    write_problem(WORK/(name+'.in'),k,layout,queries,food,dishes,early,lag,limit,orient if filter else None)
    cfg=dict(m=m,mode=mode,goal=goal,setting=setting,ticks=sorted(ticks),queries=queries,refs=refs,real=real)
    (WORK/(name+'.json')).write_text(json.dumps(cfg))
    print(name,'queries',len(queries),'starts',len(refs),'P',len(info[0]),'F',len(info[1]),'elapsed',round(time.perf_counter()-t0,3))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('m',type=int)
    p.add_argument('goal',type=int);p.add_argument('setting')
    p.add_argument('--mode',default='skill')
    p.add_argument('--ticks',default='0,4,8,12,16,20,30,40,60')
    for flag,v in [('food',2),('dishes',2),('early',23),('lag',50),('limit',4)]:p.add_argument('--'+flag,type=int,default=v)
    p.add_argument('--filter',action='store_true')
    a=vars(p.parse_args())
    a['ticks']=set(map(int,a['ticks'].split(',')))
    run(**a)


