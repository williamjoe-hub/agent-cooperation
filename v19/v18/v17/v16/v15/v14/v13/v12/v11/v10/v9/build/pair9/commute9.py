"""Respond to a committed teammate by weighting near-term agreements."""
from joint9 import plans,match,allocate
from team import _progress,_deadline
from dynamics import step
from functools import lru_cache

@lru_cache(8192)
def run(k,i,state,p,o,h,mode):
    j=1-i
    fringe=[(state,0,0,(),0)]
    best=-1e8; answer=()
    seen={state:0}
    for depth in range(20):
        ranked={}
        for z,t,r,old,err in fringe:
            for child,n,moves,mistakes in plans(k,i,z,p):
                eta=t+len(moves)
                nr=r+n
                cost=err+mistakes*(.45+1.4*max(0,1-t/10)) 
                if mode==11:
                    cost=err+mistakes*(.2+4*max(0,1-t/18))
                if mode==12:
                    cost=err+mistakes*.7
                    if not old and mistakes:
                        cost+=4*match(k,i,z,moves[0],p)[1]
                merit=nr*32-eta-cost
                bonus=_progress(k,child,o)
                if mode>=13:
                    needed=[q for q in child[4] if q>20]
                    if needed:bonus+=.45*(23-min(needed))
                    bonus-=.45*sum(v!=9 for _,v in child[5])
                gain=merit+3.6*bonus
                if eta>=h:
                    gain-=.3*(eta-h)
                    if gain>best:best=gain;answer=old or moves
                elif seen.get(child,-1e8)<merit:
                    seen[child]=merit
                    ranked[child]=(gain,(child,eta,nr,old or moves,cost))
        if not ranked:break
        fringe=[p[1] for p in sorted(ranked.values(),key=lambda p:-p[0])[:5]]
    return answer

def guide(a,z,rem,mode,p):
    k=a.k;i=a.i;j=1-i;g=a.generic
    q=getattr(a,'seq9',[])
    if q:
        u,plans=q[-1]
        if z[i]!=u[i] or z[2:]!=u[2:] or k.moves[z[i]][plans[i]]//4==z[j]//4:q.clear()
    if not q:
        moves=run(k,i,z,p,g.option,min(max(rem,24),55),mode)
        v=z
        for m in moves[:7]:
            q.append((v,m))
            v,_=step(k,v,*m)
        q.reverse()
        a.seq9=q
    if q and g.wait<17:return q.pop()[1][i]
    return None
