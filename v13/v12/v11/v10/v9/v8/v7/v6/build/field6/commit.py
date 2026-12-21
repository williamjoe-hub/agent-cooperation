"""Select a service route with the goal of avoiding either indefinite waiting or switching tasks too often."""
from robust import plan, STATIC, COORDINATED
from cross import serve
from functools import lru_cache

def choose(actor,z,mode):
    alt=actor.generic
    k,i=actor.k,actor.i
    j=1-i
    if not actor.special or alt.mode>=STATIC or alt.error>.315 or alt.n<18 or alt.wait>22:
        actor.path=[]
        return None
    if any(len(k.dist[p])!=len(k.moves) for p in k.goals+k.pots+k.onions+k.plates):return None
    old=getattr(actor,'path',[])
    if old:
        v,a=old[-1]
        if z!=v and (v[i]!=z[i] or v[2:]!=z[2:] or k.moves[z[i]][a]//4==z[j]//4 or mode=='fast'):
            old=[]
    if not old:
        style=alt.mode
        depth,beam={'fast':(41,6),'firm':(67,8),'short':(45,6),'future':(88,8),'fit':(68,8)}[mode]
        if mode=='fit' and alt.pred_error*.008/(1-.992**(alt.n-1)) < alt.error+.06:
            style=COORDINATED+alt.option
        old=list(reversed(plan(k,i,z,style,min(401-alt.n,depth+1),depth,beam,True)))
    actor.path=old
    if old:return old.pop()[1]
    return None

