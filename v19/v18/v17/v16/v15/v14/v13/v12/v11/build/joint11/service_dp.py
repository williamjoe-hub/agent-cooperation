"""Open kitchen scheduling relaxation with two independent workstation clocks."""
from probe import *

def solve(gap=0,save_routes=True):
    m=read_specs()[5]
    k,_,_=start(m,1,32)
    sources=[-1]+list(k.onions+k.plates+k.pots+k.pots+k.goals)
    d=[[k.link[a,b] if min(a,b)>0 else 1 for b in sources]for a in sources]
    assert all(sum(r==1 for r in k.dist[p].values())==1 for p in sources[1:])
    frontier={(0,0,0,0,0,0):(0,None)}
    records=[]
    # State stores each cook's last interaction, relative age, stove timers and count.
    # 0/1/2 represent incomplete stoves, 3+r means cooked in another r ticks.
    for depth in range(117):
        buf={}
        for (A,B,lag,u,v,n),(t,prefix) in frontier.items():
            for swap,(prev,other,age,delta) in enumerate(((A,B,0,lag),(B,A,lag,0))):
                if A==B==0 and swap:continue
                if prev==1:
                    moves=(3,4)
                elif prev==2:
                    moves=(5,6)
                elif prev in (5,6):
                    moves=(7,)
                else:
                    moves=(1,2)
                for c in moves:
                    eta=max(0,d[prev][c]-age)
                    if sources[c]==sources[other]:eta=max(eta,gap-delta)
                    if c in (3,4,5,6):
                        val=u if c in (3,5) else v
                        if c<5 and val>=3 or c>=5 and val<3:continue
                        if c>=5:eta=max(eta,val-3)
                    x=max(3,u-eta) if u>=3 else u
                    y=max(3,v-eta) if v>=3 else v
                    if c==3:x=23 if u==2 else u+1
                    if c==4:y=23 if v==2 else v+1
                    if c==5:x=0
                    if c==6:y=0
                    new=(c,other,min(12,eta+delta),x,y,n+int(c==7))
                    end=t+eta
                    if end>=buf.get(new,(10000,))[0]:continue
                    buf[new]=(end,(prefix,c,swap,end))
        frontier=buf
        if (depth+1)%9==0:
            t,prefix=min((value for k,value in frontier.items() if k[-1]==(depth+1)//9),key=lambda v:v[0])
            path=[]
            while prefix:
                prefix,c,swap,end=prefix
                path.append((end,c,swap))
            records.append(dict(orders=(depth+1)//9,minimum=t,actions=path[::-1]))
            print(gap,depth+1,t,len(buf),flush=True)
    if save_routes:save('open-gap%d.json'%gap,records)
    return records
def read_specs():
    return json.loads((R/'public-maps.json').read_bytes())
if __name__=='__main__':
    with ProcessPoolExecutor(2)as pool:list(pool.map(solve,(0,2)))
