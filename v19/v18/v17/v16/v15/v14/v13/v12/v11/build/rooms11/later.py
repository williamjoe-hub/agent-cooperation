import rooms11
def refine(a,z,rem,mode,prior):
    if mode==23:
        import loading11
        move=loading11.propose(a,z,rem)
        if move is not None:
            a.fired=getattr(a,'fired',0)+1
            return move
        return prior(a,z,rem)
    if mode==20:
        move=rooms11.propose(a,z,rem)
        if move is not None:
            a.fired=getattr(a,'fired',0)+1
            return move
        return prior(a,z,rem)
    from compare import assess
    return assess(a,z,rem,mode,prior)
