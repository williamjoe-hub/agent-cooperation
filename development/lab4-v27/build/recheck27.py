"""Ablation of fixed long-horizon partner continuation in unseen connected kitchens."""
def trial(e,o,old,etc):
    variant=int(etc[0])
    if variant==0:return type(e).prior25(e,o)
    if variant==1:
        import rivers25
        if not e.active:return rivers25.choose(e,o,type(e).prior25)
        return type(e).prior25(e,o)
    raise ValueError(variant)
