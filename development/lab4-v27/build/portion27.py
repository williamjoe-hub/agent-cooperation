from trunk27 import *
def trial(e,o,old,etc):
    m=e.surface24;i=e.role;k=e.k;t=o['step']
    if m==3:
        if t==0:e.left27=encode(k,o)[i]//4%k.w<k.w//2
        if not e.left27:return old(e,o)
        name='leftB' if i else 'leftA'
    else:name='broth'
    v=int(etc[0])
    if m==4 and v>=10:
        def check(e,o):
            a=old(e,o)
            w=e.turns27
            if w.ll[1]<max(w.ll[0],w.ll[2])+v%10-3:w.reject=True
            return a
        if not hasattr(e,'turns27'):
            e.turns27=Track();e.turnsClosed27=False
            w=e.turns27;raw=w.strong;w.strong=lambda v:raw(v) and not w.reject
        e.turns27.reject=False
        return decide(e,o,check,name,0)
    return decide(e,o,old,name,v)

