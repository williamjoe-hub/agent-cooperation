from unplug24 import *
def choose(e,o,old):
    k=e.k;i=e.role;z=encode(k,o)
    if not hasattr(e,'gap24'):
        e.gap24=Gap();e.s24=Belief();e.batch24=Supply()
    r=e.s24
    predictor,coef=e.config22[1]['evidence']
    evidence(r,k,r.old,z,i,predictor)
    r.update(k,z,i);r.infer(coef)
    e.batch24.update(k,z,i)
    m=type(e).mode
    a=e.gap24.resolve(k,z,i,r,5)
    if a is None and m!=9:a=e.batch24.act(k,z,i,r,m,o['step'])
    if a is not None:
        e.response.reset_motion();e.exchange.clear()
        return r.sent(a)
    return r.sent(old(e,o))
