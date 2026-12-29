"""Repair time-sensitive schedule transitions after swapping the two cooks."""

from functools import lru_cache
from itertools import zip_longest
from transfer8 import edges
from compose19 import Team as Prior, eligible, encode, realized, area, step, key, canon
import compose18, compose19


def ensemble(k):
    # Reuse only the graph the preceding planner constructed on this layout.
    return (compose19 if area(k) in (1, 2) else compose18).ensemble(k)


def repair(k, z, p, targets):
    """Align endpoint inventories with the plan in physical player order.

    When a shelf changes hands on one tick, player zero acts before player
    one. Swapping the two roles may require dropping an obsolete pickup or
    delaying the receiving interaction until the following tick.
    """
    out = []
    for i, (a, b) in enumerate(p, 1):
        hand = targets.get(i)
        v, _ = step(k, z, a, b)
        if hand and v[2:4] != hand:
            if z[2:4] == hand and a >= 4 and b >= 4:
                continue
            if a == b == 5:
                for alt in ((5, 4), (4, 5)):
                    u, _ = step(k, z, *alt)
                    if u[2:4] == hand:
                        v = u
                        a, b = alt
                        break
                else:
                    u, _ = step(k, v, 5, 4)
                    if u[2:4] == hand:
                        out.append((5, 5))
                        v = u
                        a, b = 5, 4
        out.append((a, b))
        z = v
    return tuple(out)


def retime(k, z, path):
    # The original order of visits defines acyclic constraints. Each cell can
    # be entered when its last occupant leaves it, but a station used twice in
    # one tick must be used by the first cook first.
    stacks = [[], []]
    vacated = {}
    used = {}
    ready = {p: t for p, t in zip(k.pots, z[4]) if t <= 20}
    dirs = (-k.w, k.w, 1, -1)
    for a, b in path:
        v, _ = step(k, z, a, b)
        if a < 4 and k.moves[z[0]][a] != v[0] or b < 4 and k.moves[z[1]][b] != v[1]:
            return path
        old = (z[0] // 4, z[1] // 4)
        new = (v[0] // 4, v[1] // 4)
        order = (1, 0) if new[0] == old[1] else (0, 1)
        for i in order:
            act = b if i else a
            if act == 4:
                continue
            out = stacks[i]
            if act == 5:
                if v[2 + i] == z[2 + i]:
                    continue
                c = old[i] + dirs[z[i] % 4]
                low, peer = used.get(c, (0, 0))
                t = max(len(out), low + int(peer > i))
                if c in k.pots:
                    if z[2 + i] == 5:
                        t = max(t, ready.pop(c, 0))
                    if z[2 + i] == 3 and z[4][k.pots.index(c)] == 21:
                        ready[c] = t + 20
                used[c] = t, i
            elif old[i] != new[i]:
                t = max(len(out), vacated.get(new[i], 0))
                vacated[old[i]] = t
            elif z[i] == v[i]:
                continue
            else:
                t = len(out)
            if t > len(out):
                out.extend([4] * (t - len(out)))
            out.append(act)
        z = v
    left, right = stacks
    return tuple(zip_longest(left, right, fillvalue=4))


@lru_cache(128)
def upgrade20(k, z, h, opt, path):
    idx, links, times, policy = ensemble(k)
    C = canon(k, -1)
    best = realized(k, z, path, h, opt)
    state = z
    n = 0
    sol = []
    frontier = []
    seen = {}

    def consider(state, t, n, p):
        sig, f = key(C, state)
        j = (sig, f, n)
        if seen.get(j, 500) <= t:
            return
        seen[j] = t
        q = idx.get(sig)
        if q is not None and 0 < best + 1 - n < len(times):
            eta = t + int(times[best + 1 - n, q])
            if eta <= h + 4:
                sol.append((eta, t, q, best + 1 - n, f, state, p))
        if t < h - 37:
            frontier.append((state, t, n, p))

    # Branch at each interaction on the incumbent schedule. Four extra ticks
    # allow a slightly late candidate to qualify for subsequent retiming.
    for t, (a, b) in enumerate(path[:h]):
        if not t or 5 in path[t - 1]:
            consider(state, t, n, path[:t])
        state, d = step(k, state, a, b)
        n += d
    for j, (s, t, n, p) in enumerate(frontier):
        if j >= 320:
            break
        for u, d, moves in edges(k, s, True):
            consider(u, t + len(moves), n + d, p + moves)
    if not sol:
        return path
    states = list(idx)
    tried = set()
    count = 0
    for _, t, q, x, f, u, prefix in sorted(sol):
        out = []
        targets = {}
        while x > 0 and len(out) < h - t + 4:
            j = policy[x][q]
            if j >= len(links):
                break
            q, d, p, w = links[j]
            if not p:
                break
            out.extend(((b, a) for a, b in p) if f else p)
            f ^= w
            x -= d
            targets[len(out)] = states[q][3:1:-1] if f else states[q][2:4]
        if x <= 0:
            tag = prefix + tuple(out)
            if tag in tried:
                continue
            tried.add(tag)
            candidate = prefix + repair(k, u, out, targets)
            if len(candidate) <= h and realized(k, z, candidate, h, opt) > best:
                return candidate
            candidate = retime(k, z, candidate)
            if len(candidate) <= h and realized(k, z, candidate, h, opt) > best:
                return candidate
            count += 1
            if count >= 9:
                break
    return path


class ContactTeam(Prior):
    def pair(self, obs):
        t = obs["step"]
        if (
            t == 23
            and self.k is not None
            and self.start == 0
            and t < len(self.actions)
            and eligible(self.k)
        ):
            self.actions = self.actions[:t] + upgrade20(
                self.k, encode(self.k, obs), 400 - t, self.option, self.actions[t:]
            )
        return super().pair(obs)


"""Asynchronous handoff scheduling and bounded off-route expansions.
The expanded graph stores contact choices in player order, including an
additional partially occupied shelf. A candidate must improve on the complete
old rollout before replacing its tail.
"""
from functools import lru_cache

from transfer8 import edges, walls
from team import _segment
from handoff8 import consume, make, walk
from operator import itemgetter

@lru_cache(8192)
def sites(k,s,h):
    # Keep an onion route for each pot. The best shelf is not necessarily
    # the one nearest both chefs when a bottleneck blocks their paths.
    out=[]
    for target in (k.goals if h==9 else k.pots):
        d=k.dist[target][s]
        a=[]
        for c in walls(k):
            l=k.dist[c][s];r=k.link[c,target]
            if l>=d or l+r>d+2:continue
            a.append((l+r+.25*abs(l-r),l,c))
        for _,_,c in sorted(a)[:2]:
            if c not in out:out.append(c)
    return out

@lru_cache(24576)
def extras(k,z):
    s,t,u,v,ts,it=z
    stock=dict(it)
    supply=tuple((p,0) for p,h in zip(k.pots,ts) if h>20)
    ready=tuple((p,h) for p,h in zip(k.pots,ts) if h<=20)
    need=sum(max(v-20,0)for v in ts)
    pl=(u==5)+(v==5)+sum(h==5 for _,h in it)
    qty=(u==3)+(v==3)+sum(h==3 for _,h in it)
    def dest(s,h,t,g):
        if h==1:
            a=[]
            if qty<need or (pl and ready and qty<1):
                a.append((k.onions[0],0))
            if pl<len(ready) or not pl and qty and 21 in ts:
                a.append((k.plates[0],0))
            for c,a1 in it:
                if a1==3 and supply or a1==5 and ready or a1==9:a.append((c,0))
            if g!=1 and len(it)<2:
                for c in sites(k,t,g):
                    if c not in stock and k.dist[c][s]<=k.dist[c][t]+4:a.append((c,31))
            return a
        if h==3:
            a=list(supply)
            if not supply or g==5:a.extend((p,30)for p,j in ready)
        elif h==5:
            a=list(ready)
            if not a:a.extend((p,30)for p in k.pots)
        else:a=[(k.goals[0],0)]
        if len(it)<2 and (h!=3 or g==1 or not it):
            for c in sites(k,s,h):
                if c not in stock:a.append((c,0))
        return a
    out=[]
    left=dest(s,u,t,v);right=dest(t,v,s,u)
    for x,l in left:
        for y,r in right:
            if not it and x not in k.counters and y not in k.counters:continue
            if l>=30 and r>=30:continue
            if x==y and (x in stock or x in k.counters and min(u,v)>1):continue
            if x==y and x in k.pots and u==v and (u==5 or ts[k.pots.index(x)]==21):continue
            if x==y and x in k.counters:
                if u==1:l=31
                if v==1:r=k.dist[x][s]-1
            seg=_segment(k,s,t,x,y,l,r)
            if not seg:continue
            actions,p,q=seg
            n=len(actions)
            a,b=actions[-1]
            timers=tuple(max(0,d-n+1) if d<=20 else d for d in ts)
            nxt,inc=step(k,(p,q,u,v,timers,it),5 if a==5 else 4,5 if b==5 else 4)
            if nxt[2:4]!=(u,v):out.append((nxt,inc,actions))
    return out


def options(k,z):
    yield from edges(k,z,True)
    yield from extras(k,z)
@lru_cache(1)
def tables(k):
    index,links,times,policy=ensemble(k)
    return index,links,times,policy,list(index)

@lru_cache(128)
def upgrade(k,z,path,opt,h,cap=1900):
    idx,links,table,act,states=tables(k)
    C=canon(k,-1)
    best=realized(k,z,path,h,opt)
    frontier=[];sol=[];seen={}
    def consider(q,t,n,p):
        orientation,f=key(C,q)
        stamp=(orientation,f,n)
        if seen.get(stamp,999)<=t:return
        seen[stamp]=t
        i=idx.get(orientation)
        if i is not None:
            x=best+1-n
            if 0<x<len(table):
                eta=int(table[x,i])+t
                if eta<=h+7:sol.append((eta,t,p,i,x,f,q))
        if len(frontier)<cap and t<h-24:frontier.append((q,t,n,p))
    q=z;n=0
    for t,(a,b) in enumerate(path[:h]):
        if not t or 5 in path[t-1]:consider(q,t,n,path[:t])
        q,d=step(k,q,a,b);n+=d
    for u,t,n,p in frontier:
        if len(frontier)>=cap:break
        for q,d,m in options(k,u):
            consider(q,t+len(m),n+d,p+m)
    ctr=0;seen=set()
    for _,t,p,i,x,f,state in sorted(sol)[:52]:
        out=[];targets={}
        while x>0 and len(out)<h-t+8:
            j=act[x][i]
            if j>=len(links):break
            i,d,m,w=links[j]
            if not m:break
            out.extend(((b,a)for a,b in m)if f else m)
            f^=w;x-=d
            targets[len(out)]=states[i][3:1:-1] if f else states[i][2:4]
        if x<=0:
            tag=p+tuple(out)
            if tag in seen:continue
            seen.add(tag)
            alt=p+repair(k,state,out,targets)
            if len(alt)<=h and realized(k,z,alt,h,opt)>best:return tuple(alt)
            a=retime(k,z,alt)
            if len(a)<=h and realized(k,z,a,h,opt)>best:return tuple(a)
            ctr+=1
            if ctr>=14:break
    return path


@lru_cache(16)
def balance(k,feed,width=68,bias=.2):
    left=next(s for s,t in k.dist[k.onions[0]].items()if t==1 and s in k.feed)
    right=next(s for s,t in k.dist[k.goals[0]].items()if t==1 and s not in k.feed)
    beam=[(0,0,left,right,0,0,(),None,0)]
    best=(0,0,None)
    # One iteration retires a job, not one pickup or one delivery.
    for depth in range(101):
        pool={}
        for a,c,s,t,v,w,slots,prefix,n in beam:
            if c>397:continue
            previous=dict(slots)
            for j,stock in enumerate((v,w)):
                bowl=stock>2
                if depth==0 and bowl:continue
                for b,p,d,x in make(k,s,bowl):
                    ready=max(a+d,previous.get(b,0)+1-feed)
                    _,get,fill,sell,y=consume(k,t,b,bowl)[j]
                    deadline=max(c+len(get)if depth else 0,ready+feed)
                    done=deadline+len(fill)
                    nextval=stock+1
                    if bowl:
                        done=max(done,stock)+len(sell)
                        nextval=0
                    elif stock==2: nextval=done+20
                    if done>400:continue
                    u1,u2=(v,nextval)if j else(nextval,w)
                    lag=min(4,(done-ready)//4)
                    n2=n+int(bowl)
                    rank=done+bias*ready
                    rank+=.16*(max(0,u1-done)+max(0,u2-done))
                    rank-=3.5*n2
                    key=(x,y,min(u1,3),min(u2,3),lag)
                    old=pool.get(key)
                    if old and old[0]<=rank:continue
                    carry=tuple((c0,u)for c0,u in slots if u>ready)
                    node=(prefix,(b,p,get,fill,sell,ready,deadline,done))
                    if bowl and (n2,-done)>best[:2]:
                        best=(n2,-done,node)
                    pool[key]=rank,(ready,done,x,y,u1,u2,carry+((b,deadline),),node,n2)
        if not pool:break
        beam=[row[1]for row in sorted(pool.values(),key=itemgetter(0))[:width]]
    out=[];q=best[-1]
    while q:q,row=q;out.append(row)
    return tuple(reversed(out))

def arrange(k,z,plan,feed):
    if not plan:return ()
    dest=plan[0][0]
    travel,_=walk(k,z[feed],k.onions[0])
    if z[2+feed]==3:travel=()
    other,_=walk(k,z[1-feed],dest)
    delay=max(len(travel)-1,len(other)-plan[0][6])
    A=[];B=[]
    for j,(b,p,get,fill,sell,ready,deadline,done)in enumerate(plan):
        if j==0:p=travel+p[1:];get=other
        A.extend([4]*(ready+delay-len(p)-len(A)))
        A.extend(p)
        B.extend([4]*(deadline+delay-len(get)-len(B)))
        B.extend(get)
        B.extend([4]*(done+delay-len(sell)-len(fill)-len(B)))
        B.extend(fill);B.extend(sell)
    A.extend([4]*(len(B)-len(A)))
    return tuple(zip(B,A) if feed else zip(A,B))



@lru_cache(128)
def pipeline(k,z,path,opt):
    feed=int(z[1] in k.feed)
    if z[2+feed] not in (1,3) or z[3-feed]!=1 or z[4:]!=((23,23),()):return path
    best=realized(k,z,path,399,opt)
    for width,bias in ((78,0.),(64,.67),(52,.135)):
        plan=balance(k,feed,width,bias)
        if not plan:continue
        q=arrange(k,z,plan,feed)
        if q:
            val=realized(k,z,q,399,opt)
            if val>best:path,best=q,val
    return path


class Team(ContactTeam):
    def pair(self,obs):
        t=obs['step']
        if t==1 and self.k is not None and self.start==0 and self.k.bridge:
            pair=super().pair(obs)
            k=self.k
            if t<len(self.actions) and len(k.pots)==2 and len(k.onions)==len(k.goals)==len(k.plates)==1:
                self.actions=self.actions[:1]+pipeline(k,encode(k,obs),self.actions[1:],self.option)
                return list(self.actions[t])
            return pair
        if t==24 and self.k is not None and self.start==0 and t<len(self.actions) and eligible(self.k) and area(self.k) in (2,3):
            self.actions=self.actions[:t]+upgrade(self.k,encode(self.k,obs),self.actions[t:],self.option,400-t)
        return super().pair(obs)
