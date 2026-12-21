"""Estimate lost trips from recurrence instead of treating a long walk as inactivity."""
from work13 import area
from work_rescue import swap,save_path
from robust import journeys,alone
def divert(r,k,z,i,h,m):
    s,q,x,y,t,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    if not hasattr(r,'renew'):
        r.renew=r.fails=0
        r.distress=0
        r.hist13=[]
    r.hist13.append((s//4,x))
    if len(r.hist13)>23:r.hist13.pop(0)
    confined=len(set(r.hist13[-14:]))<=4 and len(r.hist13)>=12
    idle=r.dry>17 and r.hand>=13
    if m==40:
        chance=idle or r.carry>13 and confined or r.since>48 and r.dry>12
    elif m==41:
        chance=r.carry>=17 or r.reps>0 and r.carry>=11 or r.dry>=19 or r.since>=44
    elif m==42:
        chance=r.dry>24 or r.carry>17 and (confined or r.reps or r.static>=4)
    elif m==43:
        chance=(r.carry>8 and r.reps>=1)or (r.carry>10 and r.heat>7)or r.dry>15 or r.since>53
    elif m==44:
        chance=r.dry>24 or r.hand>22 or r.since>49
    else:chance=r.carry>=16 and r.reps or r.dry>=18 or r.since>48
    if chance and r.n>=r.renew+5:
        r.renew=r.n+(23 if m in (41,44)else 11)
    if r.renew<r.n and not r.stack:return
    if r.stack:
        p,a,b=r.stack[-1]
        if s==p and x==a and k.moves[p][b]//4!=q//4 and a==x:
            r.stack.pop()
            return b
        r.stack.clear()
    if r.attempts>=59:return
    block=q//4
    if r.carry>=14 and x!=1 and (r.reps or r.static>=3 or r.carry>25):
        if x==9:targets=k.goals
        else:targets=[p for p,v in zip(k.pots,t) if (v>20)==(x==3)]
        access=journeys(k,s,block)
        if (not any(p in access for p in targets) or (r.carry>=27 and confined and x!=9)) and h>17:
            stores=[(len(path),c,path) for c in k.counters if c not in dict(it) for face,path in access.get(c,())]
            if stores:
                steps,c,path=min(stores)
                save_path(r,k,z,i,path,14)
                r.unload=(c,h)
                return r.stack.pop()[2]
    r.attempts+=1
    if hasattr(r,'unload') and h>=r.unload[1]-16 and x==1 and r.unload[0]in dict(it):
        free=journeys(k,s,block)
        goals=k.onions if max(t)>20 else k.plates
        choices=[(len(path),path)for c in goals for face,path in free.get(c,())]
        if choices:
            save_path(r,k,z,i,min(choices)[1],14)
            return r.stack.pop()[2]
    path=alone(k,block,(s,x,t,it),min(h,146))
    if path:
        save_path(r,k,z,i,path,20)
        if r.stack:return r.stack.pop()[2]
    if r.reps or confined:
        if k.ring and x==9 and r.carry>=20 and r.static>=2:return
        r.fails+=1
        opts=[(sum(v//4!=s1//4 for v in k.moves[s1][:4]),n) for n,s1 in enumerate(k.moves[s][:4])if s1//4 not in (s//4,block)]
        if opts:return sorted(opts,reverse=True)[(r.fails//4)%len(opts)][1]

