"""General one- or two-counter scheduling with no reserved receiving actor."""
from cadence24b import Shift,market,room,incident
from exchange34 import Plan as Parent,priced,distances,DUAL,PAIR
from itertools import chain


def pantry(k,arms,keep=1,items=(3,5,9),slack=5):
    added={c for c,h,f,g in arms}
    avail=room(k,arms)
    result=[]
    poses={c:[s for s,d in k.dist[c].items()if d==1]for c in k.counters}
    for h in items:
        source={3:k.onions[0],5:k.plates[0],9:k.goals[0]}[h]
        for p in k.pots:
            ranks=[]
            for c in k.counters:
                if c not in added and len(poses[c])>avail:continue
                for pos in poses[c]:
                    near=k.dist[p][pos]
                    far=k.dist[source][pos]
                    detour=far+near-k.link[source,p]
                    if near>6 or far<2 or detour>slack:continue
                    q=.85*near+.60*detour+.13*abs(far-near)-.1*(c in added)
                    ranks.append((q,c,h,pos))
            seen=set()
            for _,c,h,pos in sorted(ranks):
                if c in seen:continue
                if c not in added:
                    if len(poses[c])>avail:continue
                    avail-=len(poses[c]);added.add(c)
                seen.add(c)
                row=(c,h,pos,pos)
                if row not in result:result.append(row)
                if len(seen)>=keep:break
    return tuple(result)


def split(s):
    if s<DUAL:return (s,) if s else ()
    return ((s%DUAL)//PAIR,s%PAIR)


def pack(u,v):
    if u<v:u,v=v,u
    return DUAL+u*PAIR+v


class Depot(Shift):
    def __init__(self,k,arms,lag,gap,keep=1,items=(3,5,9),slack=5,count=2,allow=0,margin=2,side=0,repeat=0,role=0):
        extra=pantry(k,arms,keep,items,slack) if keep else ()
        if role==1:extra=()
        if role==2:arms=()
        sites=tuple(dict.fromkeys(c for c,h,f,g in arms+extra))
        super().__init__(k,arms+extra,lag,3)
        self.stash={3:(),5:(),9:()}
        self.arms=arms;self.extra=extra
        self.gap=gap;self.count=count;self.allow=allow;self.margin=margin
        self.repeat=repeat
        take={};put={3:{},5:{},9:{}}
        for c,h,f,g in extra+arms:
            y=self.ix[f]
            code=(self.site[y]+1)*10+h
            put[h][y]=(code,f==g)
            pick=take.setdefault(code,set())
            pick.add(self.ix[g])
            if side==1:pick.add(y)
            if side==2:pick.update(self.at[self.site[y]])
        self.put={h:tuple((y,s,m)for y,(s,m) in entries.items())for h,entries in put.items()}
        self.take={code:tuple(sorted(rows))for code,rows in take.items()}
        self.depot_cache={}
        self.record={}
        self.raw_shelves=sites

    def local(self,a,b,v,w):
        if a==3:
            if min(v,w)>20 or max(v,w)<6:return False
            if self.allow==0 and max(v,w)>20 and (max(v,w)!=21 or b%10!=3):return False
            if self.allow==1 and max(v,w)>21:return False
            return True
        if a==5:
            if not 2<=min(v,w)<=20:return False
            if self.allow==0 and max(v,w)>20:return False
            return True
        return self.allow>=2 or min(v,w)<=20

    def jobs(self,a,b,v,w,s):
        s=abs(s)
        key=a,b,v,w,s
        cache=self.depot_cache
        entries=cache.get(key)
        if entries is not None:return entries
        if len(cache)>24000:cache.clear()
        entries=cache[key]=self.options(a,b,v,w,s)
        return entries

    def options(self,a,b,v,w,s):
        current=split(s)
        pending=[q%10 for q in current]
        out=[]
        if a==1:
            need=max(0,v-20)+max(0,w-20)
            hot=(v<=20)+(w<=20)
            have=(b%10==3)+pending.count(3)
            bowls=(b%10==5)+pending.count(5)
            if need>have or (hot and have<1) or (have<2 and self.count==2 and min(v,w)<=20 and max(v,w)>7 and s and self.repeat):
                out.extend((y,0,3,0,s)for y in self.at[0])
            if hot>bowls or (not bowls and min(v,w)<=21):
                out.extend((y,0,5,0,s)for y in self.at[1])
            for q in current:
                h=q%10
                if h==5 and min(v,w)>21:continue
                if h==3 and max(v,w)<=20 and b%10!=5:continue
                other=next((x for x in current if x!=q),0)
                out.extend((y,0,h+10,0,other)for y in self.take[q])
            return out
        out.extend((y,d,t,j,s)for y,d,t,j,_ in super().jobs(a,b,v,w,0))
        if a not in (3,5,9) or len(current)>=self.count:return out
        if s and not self.repeat and a in pending:return out
        local=self.local(a,b,v,w)
        for y,q,is_local in self.put[a]:
            if is_local and not local:continue
            if s:
                if q//10==s//10:continue
                if self.repeat==0 and b!=1:continue
                if self.repeat<2 and a==5 and 5 in pending:continue
                value=pack(s,q)
            else:value=q
            out.append((y,0,1,0,value))
        return out

    def edges(self, z):
        x, ms, a, b, v, w, s = z
        mask = ms >> self.n
        n = self.n
        A = self.jobs(a, b, v, w, s)
        B = self.jobs(b, a, v, w, -s)
        reach = self.addr(x, mask)
        l0 = l1 = 200
        if A and B:
            for y, rest, _, _, stock in A:
                if stock and not s:
                    continue
                d = reach[y][0] + 1
                val = rest if rest > d else d
                if val < l0:
                    l0 = val
            for y, rest, _, _, stock in B:
                if stock and not s:
                    continue
                d = reach[y + n][0] + 1
                val = rest if rest > d else d
                if val < l1:
                    l1 = val
        gap = self.gap
        for flip, tasks, flag, peer, other in ((0, A, 0, l1, b), (1, B, n, l0, a)):
            for y, rest, new, i, g in tasks:
                V = (23 if new == 9 else v - 1) if i == 1 else -1
                W = (23 if new == 9 else w - 1) if i == 2 else -1
                reward = int(i == 3)
                if flip and not rest and ms >> y & 1:
                    child = (
                        y,
                        1 << (n + x),
                        new,
                        other,
                        v if V < 0 else V,
                        w if W < 0 else W,
                        g,
                    )
                    yield child, 0, reward, 1
                limit = peer + gap
                if g and g != s:
                    limit = peer + self.margin
                if rest > limit or reach[y + flag][0] >= limit:
                    continue
                for d, out in self.after(x, mask, y + flag, rest):
                    if d > limit:
                        break
                    m = incident(v, d) if V < 0 else V
                    r = incident(w, d) if W < 0 else W
                    yield (y, out, new, other, m, r, g), d, reward, flip


class Plan(Parent):
    def __init__(self,k,cap=90000,lag=2,sh=2,scale=1.12,gap=4,face=False,slack=2,**kwargs):
        def actor(k,arms,lag,gap):return Depot(k,arms,lag,gap,**kwargs)
        super().__init__(k,cap,lag,sh,scale,gap,face=face,slack=slack,actor=actor)

