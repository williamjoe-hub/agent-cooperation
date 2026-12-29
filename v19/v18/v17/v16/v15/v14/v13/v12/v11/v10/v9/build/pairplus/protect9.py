"""Retain the independent responder for predictable, unhurried teammates."""
def decide(a,z,remaining,base):
    if a.unseen or not a.k.ring:
        return None
    g=a.generic
    score=min(a.scores)/max(1,a.acc)
    if g.n>=30 and score<.17 and g.moves<.70*g.n and g.error>score:
        a.prefer9=True
    if getattr(a, 'prefer9',False):
        return None
    return base(a,z,remaining)
