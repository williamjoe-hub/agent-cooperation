def candidate(a,z,rem,mode,base):
    g=a.generic
    score=min(a.scores)/max(1,a.acc)
    if mode==5:
        if g.n>=18 and score<.20 and score+.028<g.error:
            a.prefer9=True
        if getattr(a,'prefer9',False):return None
    if mode==6:
        if g.n>=20 and g.changes>=.12*g.n and score<.17:
            a.prefer9=True
        if getattr(a,'prefer9',False):return None
    if mode==7:
        if g.n>=27 and g.moves<.66*g.n and score<.20:
            a.prefer9=True
        if getattr(a,'prefer9',False):return None
    if mode==8:
        if g.n<28:return None
        if not hasattr(a,'prefer9'):
            a.prefer9=score<.19 or g.changes>.12*g.n and score<g.error+.02
        if a.prefer9:return None
    if mode>=9:
        from adaptive import final
        return final(a,z,rem,mode,base)
    return base(a,z,rem)
