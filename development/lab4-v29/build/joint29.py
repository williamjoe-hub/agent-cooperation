"""Short-horizon workload estimates and assignment costs, relative to both cooks.
Costs indicate when an offer can beat a direct return and when both sides need to help.
"""
from functools import lru_cache
import numpy as np
from route29 import Pilot,frames as base_frames
from option25 import paths,FAR

@lru_cache(96)
def frames(k,method):
    order,sign,pick=base_frames(k,method)
    index=np.broadcast_to(np.arange(1152,dtype='i'),(len(order),1152)).copy()
    index[:,:896]=order
    for q,row in enumerate(pick):
        if row[3]==4:
            index[q,896:1024]+=128
            index[q,1024:]-=128
    mult=np.ones((len(order),1152),'f')
    mult[:,:896]=sign
    return index,mult,pick
def values(k,x,h,p,method):
    order,sign,pick=frames(k,method)
    A,a,B,b,C,c=p
    xx=x[order]*sign
    val=np.tanh(np.tanh(xx@A+a)@B+b)@C+c
    return h+np.take_along_axis(val[:,:18],pick,axis=1).mean(0)

def gap(a):return .12*min(14,max(-14,a))
def norm(a):return .05*min(30,max(-30,a))
def td(a):return .021*min(84,a)

@lru_cache(12000)
def stations(k,u,p):
    o=k.onions[0];b=k.plates[0];g=k.goals[0]
    r=paths(k,u)
    after=paths(k,r[p].end)
    f=r[o].d+paths(k,r[o].end)[p].d
    q=r[b].d+paths(k,r[b].end)[p].d
    loop=after[o].d+paths(k,after[o].end)[p].d
    dishes=after[b].d+paths(k,after[b].end)[p].d
    return r[p].d,after[g].d,f,q,loop,dishes

@lru_cache(16000)
def pull(k,u,p,c):
    r=paths(k,u)[c]
    after=paths(k,r.end)
    return r.d+after[p].d,r.d+after[k.onions[0]].d,r.d+after[k.plates[0]].d
class Planner(Pilot):
    def features(self,z,t):
        x,h=super().features(z,t)
        k=self.k;i=self.i;poses=z[i],z[1-i];hands=z[2+i],z[3-i]
        o=k.onions[0];b=k.plates[0];g=k.goals[0];left=400-t
        stock=dict(z[5]);shelf=[0]*4;out=[]
        for p,tick in zip(k.pots,z[4]):
            need=max(tick-20,0)
            first=[];plate=[];fill=[];bowl=[];go=[];total=[]
            for a in (0,1):
                u=poses[a];v=poses[1-a]//4;l=hands[a]
                r=paths(k,u);block=paths(k,u,v)
                d,delivery,f,q,loop,dishes=stations(k,u,p)
                short=f;nextplate=q
                for c,kind in z[5]:
                    if c not in r:continue
                    if kind==3:short=min(short,pull(k,u,p,c)[0])
                    if kind==5:nextplate=min(nextplate,pull(k,u,p,c)[0])
                pen=0 if l==1 else r[g].d+2 if l==9 else 4
                first.append(d if l==3 else short+pen)
                plate.append(d if l==5 else nextplate+pen)
                fill.append(loop);bowl.append(dishes);go.append(delivery)
                ready=first[a]+(need-1)*loop+20 if need else tick+1
                pickup=ready-20+dishes if need else plate[a]
                total.append(max(ready,pickup)+delivery)
                out.extend(map(norm,(d,f,q,delivery,loop,dishes)))
                out.extend((gap(f-short),gap(q-nextplate)))
                out.extend(gap(block.get(c,FAR).d-r[c].d)for c in (p,o,b))
                out.extend(c not in block for c in (p,b,o))
                out.extend((norm(first[a]),norm(plate[a]),td(total[a]),td(ready),
                           gap(ready-pickup),gap(left-total[a]),total[a]<=left,pickup<=ready,l==5 and not need,l==3 and need>0))
                out.extend(r[c].end//4==v for c in (p,o,b,g))
            best=999;types=[[999]*3,[999]*3]
            for c in range(need+1):
                eta=[first[a]+(n-1)*fill[a]if n else 0 for a,n in enumerate((c,need-c))]
                ready=max(eta)+20 if need else tick+1
                for a in (0,1):
                    take=eta[a]+bowl[a]if eta[a]else plate[a]
                    duration=max(ready,take)+go[a];best=min(best,duration)
                    for side in (0,1):
                        kind=0 if eta[side]else 1 if side==a else 2
                        types[side][kind]=min(types[side][kind],duration)
            out.extend((td(best),gap(left-best),best<=left,best+4<=left))
            for a in (0,1):
                for cost in types[a]:out.extend((gap(cost-best),cost==best))
                out.extend((gap(total[a]-best),gap(plate[a]-plate[1-a]),gap(first[a]-first[1-a]),gap(go[a]-go[1-a])))
            home=paths(k,poses[0]);at=home[p];side=paths(k,at.end)
            for u,(c,_) in enumerate(self.post):
                own,trip,door=pull(k,poses[0],p,c)
                peer=pull(k,poses[1],p,c)[0]
                back=pull(k,at.end,p,c)[0]
                gain=at.d+side[o].d-trip-back;gainB=at.d+side[b].d-door-back
                out.extend(map(gap,(gain,gainB,fill[0]-back,bowl[0]-back,first[0]-own,first[1]-peer,plate[0]-own,plate[1]-peer)))
                across=home[c].end//4!=side[c].end//4
                can=need>=2 and hands[0]==3 and c not in stock
                out.extend((across,stock.get(c)==3 and own<=first[0],stock.get(c)==5 and own<=plate[0],gain>0 and can))
                if can and left>36 and home[c].d<=4 and across:shelf[u]=max(shelf[u],gain)
            out.extend([0]*12*(4-len(self.post)))
        for u,weight in enumerate(shelf):
            if weight and h[6+u]>-40:h[6+u]+=.45*min(8,weight)
        return np.concatenate((x,np.asarray(out,'f'))),h

