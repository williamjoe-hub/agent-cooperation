import decongest11,rooms11
def assess(a,z,rem,mode,prior):
    if mode in (21,22):
        u=decongest11.propose(a,z,rem)
        if u is not None:
            a.fired=getattr(a,'fired',0)+1
            return u
    if mode==22:
        u=rooms11.propose(a,z,rem)
        if u is not None:
            a.fired=getattr(a,'fired',0)+1
            return u
    return prior(a,z,rem)
