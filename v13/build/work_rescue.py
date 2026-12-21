"""Recovery route for jammed workstations and stalled hand-offs."""
from robust import alone,journeys
from work13 import area
from dynamics import step
def save_path(r,k,z,i,moves,lock):
    s=z[i];x=z[2+i];timers=z[4]
    for m in moves[:lock]:
        r.stack.append((s,x,m))
        s=k.moves[s][m]
        if m==5:break
    r.stack.reverse()
def swap(r,k,z,i,h,m):
    s,q,x,y,ts,loose=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    block=q//4
    if r.stack:
        pose,hand,a=r.stack[-1]
        if pose==s and hand==x and k.moves[s][a]//4!=block:
            r.stack.pop()
            return a
        r.stack.clear()
    need=0
    if x==9 and r.carry>=max(12, min(k.dist[g][s]for g in k.goals)+4):need=1
    if r.dry>=21 or min(ts)==0 and r.heat>=23 and (r.carry>=12 or r.hand>=16):need=2
    if m in (11,12,13) and r.since>42 and r.hand>13:need=3
    if m in (12,13,14) and (r.dry>=13 or r.since>=58 or r.reps>=2 and r.carry>=8):need=4
    if m==15 and need!=1 and r.carry<21:return
    if not need:return
    grid=journeys(k,s,block)
    if m in (13,14,15) and r.carry>=14 and x!=1 and (r.reps or r.static>=3):
        if x==9:targets=k.goals
        else:targets=[p for p,t in zip(k.pots,ts) if (t>20)==(x==3)]
        if not any(p in grid for p in targets):
            stores=[(len(path),c,path) for c in k.counters if c not in dict(loose) for face,path in grid.get(c,())]
            if stores:
                steps,c,path=min(stores)
                save_path(r,k,z,i,path,14)
                r.unload=(c,h)
                return r.stack.pop()[2]
    if r.attempts>=45:return
    if hasattr(r,'unload') and h>=r.unload[1]-15 and x==1 and r.unload[0]in dict(loose):
        choices=[(len(path),path)for c in k.onions for face,path in grid.get(c,())]
        if max(ts)>20 and choices:
            save_path(r,k,z,i,min(choices)[1],14)
            return r.stack.pop()[2]
    r.attempts+=1
    path=alone(k,block,(s,x,ts,loose),min(h,130))
    if path:
        save_path(r,k,z,i,path,22)
        if r.stack:return r.stack.pop()[2]
    if m in (11,12,13) and r.reps and r.static<4:
        opts=[(sum(v//4!=s1//4 for v in k.moves[s1][:4]),n) for n,s1 in enumerate(k.moves[s][:4])if s1//4 not in (s//4,block)]
        if opts:return max(opts)[1]

