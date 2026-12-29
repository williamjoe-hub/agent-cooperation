"""Policy support for a teammate that persistently plays a greedy style."""
from decide24 import decision,commit
def route(r):
    if r.n<16 or min(r.loss)>.074*r.n or sum(r.prob[:3])<.65:return
    return 1 if r.lp[1]>max(r.lp[0],r.lp[2])+.5 else 8
def respond(e,obs,old,books,g):
    r=e.sense24
    if g in books and r.frozen<5 and r.clash<4 and r.quiet<31:
        u=decision(e,r.previous,g,books,obs['remaining'])
        if u is not None and (u!=r.last or r.frozen<2 or u==4):return commit(e,u)
    return old(e,obs)

