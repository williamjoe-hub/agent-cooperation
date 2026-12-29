def final(a,z,rem,mode,base):
    g=a.generic
    score=min(a.scores)/max(1,a.acc)
    if mode==9:
        if g.n>=28 and score<.21 and g.moves+g.changes<.84*g.n:
            a.prefer9=True
    if mode==10:
        if g.n>=25 and score<.19 and g.error>=score+.025 and g.changes>.115*g.n:
            a.prefer9=True
    if mode==11:
        if g.n>=35 and score<.20 and g.changes>.12*g.n and g.moves<.69*g.n:
            a.prefer9=True
    if mode==12:
        if g.n>=30 and score<.17 and g.moves<.7*g.n and g.error>score:
            a.prefer9=True
    if mode==13:
        if g.n>=42 and score<.18 and g.moves<.62*g.n and g.error>score:
            a.prefer9=True
    if mode==14:
        if g.n>=36 and score<.17 and g.changes>=.13*g.n and g.moves<.68*g.n and g.error>score:
            a.prefer9=True
    if mode==15:
        if g.n>=28 and score<.17 and g.moves<.65*g.n and g.error>score+.035:
            a.prefer9=True
    if mode>=20:
        from protect9 import decide
        return decide(a,z,rem,base)
    if getattr(a,'prefer9',False):return None
    return base(a,z,rem)
