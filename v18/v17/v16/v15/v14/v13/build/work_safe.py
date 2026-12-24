"""Compare actual motion against the remaining shortest path, and stop a tug-of-war."""
from work13 import track
from work_rescue import swap, save_path
from work_tunnel import divert
from adaptive12 import target,forecast
from functools import lru_cache
@lru_cache(8192)
def detach(k,s,p,q,prefer):
    # From our current pose find a bay allowing another cook to pass.
    seen={s//4,q//4}; nodes=[(s,())]
    answers=[]
    for u,path in nodes:
        if u//4 not in p and path:
            degree=sum(w//4!=u//4 for w in k.moves[u][:4])
            depth=(k.dist[prefer][u] if prefer else 0)
            answers.append((len(path)*1.25+depth*.6-.22*degree,path))
            continue
        if len(path)>=6:continue
        for a,v in enumerate(k.moves[u][:4]):
            if v//4 not in seen:
                seen.add(v//4)
                nodes.append((v,path+(a,)))
    return min(answers)[1]if answers else ()
def plan(r,k,z,i,h,m):
    s,q,x,y,t,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    if not hasattr(r,'walked'):
        r.walked=[];r.wait=0;r.give=0;r.path=();r.silent=0
    if not r.carry:r.walked.clear()
    r.walked.append(s)
    if len(r.walked)>28:r.walked.pop(0)
    if r.stack:
        v,d,a=r.stack[-1]
        if (v,d)==(s,x)and k.moves[s][a]//4!=q//4:return r.stack.pop()[2]
        r.stack.clear()
    if r.wait>0:
        r.wait-=1
        if q//4 in r.path:return 4
        r.wait=0
    if r.silent>0:r.silent-=1;return
    goals=target(k,z,1-i);peer=target(k,z,i)
    if len(r.walked)<6:return
    k0=len(r.walked)-1
    d=k.dist
    progress=(d[goals][r.walked[0]]-d[goals][s])if goals else 0
    stuck=k0-max(0,progress)
    if x==5 and min(t)>0 and min(t)<21 and d[k.pots[t.index(min(t))]][s]<4:return
    if m in (100,101,102,103,105,107):
        threshold=5 if m in (100,103)else 8
        if stuck>=threshold and peer and r.hand>=3 and (r.reps or r.hand>=7):
            p=forecast(k,q,peer)
            if s//4 in p[:7] and (x!=9 or stuck>=11):
                steps=detach(k,s,p,q,goals)
                if steps:
                    r.path=p[:min(7,len(steps)+4)]
                    r.silent=6;r.wait=min(len(steps)+2,5)
                    save_path(r,k,z,i,steps,9)
                    return r.stack.pop()[2]
    if m==100:return
    if m in (101,104):trigger=stuck>=11 and (r.reps or r.static>=4 or r.carry>=18 or r.dry>=21)
    elif m in (102,105):trigger=stuck>=7 and (r.reps or r.static>=3 or r.dry>=16)
    elif m in (103,106):trigger=stuck>=6 and r.hand>=11 or stuck>=9
    elif m in (107,108):trigger=stuck>=14 and (r.static>=6 or r.hand>=16 or r.dry>=26)
    else:trigger=stuck>=8 and (r.reps or r.dry>=18)
    if not trigger:return
    if goals:
        ways=track(k,s,q//4,goals)
        if ways:
            duration,path,_=min(ways)
            if duration<=d[goals][s]+5 or stuck>=12:
                save_path(r,k,z,i,path,16)
                return r.stack.pop()[2]
    return swap(r,k,z,i,h,14)

