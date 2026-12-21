def test(a,z,rem,mode,base):
    if mode==0:return base(a,z,rem)
    if mode==1:return None
    g=a.generic
    score=min(a.scores)/max(1,a.acc)
    if mode==2:
        if score<.27:return None
    if mode==3:
        if g.n<25:return None
        if not hasattr(a,'use9'):a.use9=score>=.26 and g.error>=.20
        if not a.use9:return None
    if mode==4:
        if g.error<.27:return None
    if mode>=5:
        from nextgate import candidate
        return candidate(a,z,rem,mode,base)
    return base(a,z,rem)
