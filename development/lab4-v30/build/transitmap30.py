"""Single-cook shortest production paths through either face of four racks.
These independent subproblems ignore cooking and the other cook. They price a
decision's opportunity cost without predicting a future joint trajectory.
"""
from functools import lru_cache
import numpy as np
from coord import distance
from pierroute30 import geometry

# Eight possible one-pot production runs and mixed runs needing both pots.
TASKS=((1,0),(2,0),(3,0),(4,0),(5,0),(6,0),(0,1),(0,2),(0,3),(0,4),(0,5),(0,6),
       (1,1),(2,1),(1,2),(2,2))
FULL=324
SIZE=32*FULL*16
@lru_cache(6)
def table(k):
    cells=geometry(k)[0]
    faces=[]
    index=[]
    for j,c in enumerate(cells):
        u=[]
        if c>=0:
            for a,d in enumerate((-k.w,k.w,1,-1)):
                if c-d in k.floor:
                    u.append(len(faces))
                    faces.append(4*(c-d)+a)
        index.append(u)
    # Only the endpoints of interactions appear between two decisions.
    allcost=np.full((FULL,len(faces)),999,'i')
    for j,x in enumerate(faces):
        for a,d in distance(k,x).items():allcost[a,j]=1+d
    costs=allcost[faces]
    # State 0..15 has no held item. 16..31 carries an onion.
    # build sparse min-plus transition layers, with predecessor masks implicit
    groups=[]
    for j in (0,5,6,7,8):
        if not index[j]:continue
        if j:
            bit=1<<(j-5)
            mask=np.arange(16,dtype='i')
            put=mask[(mask&bit)==0]
            groups.extend([(put+bit,put+16,f)for f in index[j]])
            groups.extend([(put+16,put+bit,f)for f in index[j]])
        else:
            mask=np.arange(16,dtype='i')
            groups.extend([(mask,mask+16,f)for f in index[j]])
    # Build transition lists by origin mask. A positive cost ensures convergence.
    outs=[[] for i in range(32)]
    for fr,to,p in groups:
        for a,b in zip(fr,to):outs[a].append((b,p))
    begin=np.cumsum([0]+list(map(len,outs)))[:-1]
    ix=np.asarray([v for row in outs for v in row],dtype='i').T.copy()
    starts=np.repeat(np.arange(32),list(map(len,outs)))
    # Some kitchens have no rack. Always retain the feed estimate as an option.
    ends=np.zeros((len(outs),len(faces)),'i')
    values={(0,0):ends.copy()}
    heads=np.full((32,len(faces),len(TASKS)),999,'i')
    for steps in range(1,7):
        entries=[(j,u,v)for j,(u,v)in enumerate(TASKS)if u+v==steps]
        if not entries:continue
        n=len(entries)
        direct=np.full((32,len(faces),n),999,'i')
        for h,(j,u,v) in enumerate(entries):
            for count,slot,prior in ((u,2,(u-1,v)),(v,3,(u,v-1))):
                if not count:continue
                for p in index[slot]:
                    direct[16:,p,h]=1+values[prior][:16,p]
        # action ending at p is priced by travel to its exact facing pose, plus interaction
        def reach(a,cost):
            q=np.minimum.reduce(a[:,None,:,:]+cost[None,:,:,None],axis=2)-1
            return np.minimum(q,999)
        small=reach(direct,costs)
        for spin in range(40):
            # Each shelf face is reachable through at most one inventory successor.
            link=direct.copy()
            link[starts,ix[1]]=1+small[ix[0],ix[1]]
            new=np.minimum(direct,link)
            shorter=reach(new,costs)
            if np.array_equal(shorter,small):break
            small=shorter
        else:raise ValueError('non-converging transport graph')
        for h,(j,u,v)in enumerate(entries):
            values[u,v]=small[:,:,h].copy()
            heads[:,:,j]=new[:,:,h]
    # Roll out from an arbitrary position and orientation only once per board.
    tab=np.full((32,FULL,16),250,'i')
    for p in range(len(faces)):
        np.minimum(tab,heads[:,p,None,:]+allcost[None,:,p,None]-1,out=tab)
    return np.ascontiguousarray(tab,dtype='u1')

def encode(k,g):
    return np.ascontiguousarray(np.concatenate((g,table(k).ravel().view('i'))),'i')

def vector(pilot,dest,h):
    from option25 import paths
    k=pilot.k;prices=table(k);s,q=pilot.p;hand,ally=pilot.h
    shelves=pilot.cells[5:9];stock=pilot.stock
    mask=sum(1<<i for i,c in enumerate(shelves)if c>=0 and stock.get(c,0)==3)
    now=prices[mask+16*(hand==3),s]
    x=np.zeros((24,16),'f')
    x[16]=now/64.
    x[17]=prices[mask+16*(ally==3),q]/64.
    x[18]=(prices[16*(hand==3),s].astype('i')-now)/24.
    x[19]=(prices[16*(ally==3),q].astype('i')-prices[mask+16*(ally==3),q])/24.
    x[20]=(now.astype('i')-prices[mask+16*(ally==3),q])/20.
    a,b=pilot.timer
    x[21]=[float(i<=max(a-20,0) and j<=max(b-20,0))for i,j in TASKS]
    x[22]=[float(i<=max(a-20,0)+3 and j<=max(b-20,0)+3 and int(t)<=400-pilot.t-19)for (i,j),t in zip(TASKS,now)]
    x[23]=[float(i==max(a-20,0) and j==max(b-20,0))for i,j in TASKS]
    if hand not in (1,3):return x.ravel()
    start=paths(k,s)
    for r,c in enumerate(dest):
        if h[r]<-40 or c<0:continue
        go=start[c]
        to=go.end
        if r==0 and hand==1:
            after=prices[mask+16,to]
        elif r in (2,3) and hand==3:
            offset=6*(r-2)
            after=np.full(16,999,'i')
            after[offset]=0
            after[offset+1:offset+6]=prices[mask,to,offset:offset+5]
            after[12:]=prices[mask,to,[6,12,7,14] if r==2 else [0,1,12,13]]
        elif c in shelves and c>=0:
            bit=1<<shelves.index(c)
            if hand==1 and stock.get(c,0)==3:after=prices[mask-bit+16,to]
            elif hand==3 and c not in stock:after=prices[mask+bit,to]
            else:continue
        else:continue
        x[r]=-np.clip(go.d+after.astype('i')-now,0,20)/12.
    return x.ravel()
