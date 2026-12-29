"""Convert the two local partner beliefs into a constrained policy change."""
def call(m,t,q,s,bad,strong,variant):
    if t<21 or t>52 or strong or bad<max(3,.147*t):return False
    rule,bc,p,pg,cold=map(float,s)
    if rule>.24:return False
    if variant==1:
        if m==3:return p+cold>.55
        if m==5:return bc<.5
        if m==9:return p>.62 and q[3]<.2 and pg<.09
        if m==7:return p>.41 and pg<.125 and q[3]<.25
        if m==6:return p+cold>.66 and pg<.11 and q[3]<.29
        return p>.48 and pg<.11 and q[3]<.29
    if variant==2:
        return p+cold>.58 and bc<.26 and pg<.31 and q[3]<.43
    if variant==3:
        return p>.72 and pg<.085 and (bc<.10 or t>=38) and q[3]<.24
    if variant==4:
        return (pg>.66 or q[3]>.65)and bc<.24 and cold<.45
    if variant==5:
        return p+cold>.36 and max(q[1],bc)<.45 and pg<.36
    if variant==6:
        return cold>.4 and max(q[1],bc)<.36 and pg<.31
    if variant==7:
        return pg>.37 and bc<.3 and p<.45
    if variant==8:
        return max(pg,cold)>.31 and bc<.20
    if variant==9:
        return p>.43 and pg<.21 and bc<.27
    return False

