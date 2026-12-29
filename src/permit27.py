"""Switching rule evaluated solely on the current episode's prediction and action likelihoods."""
def gate(m,t,q,s,bad,strong,mode):
    if t<21:return False
    r,b,p,g,c=map(float,s)
    if r>.24:return False
    if m==6 and (strong or bad<max(3,.122*t)):return False
    sure=not strong and bad>=max(3,.147*t)
    if mode==0:return False
    # Late evidence can break a tie between a learned policy and a scripted one.
    high=p>.70 and g<.085 and r<.06 and b<.20 and q[3]<.23
    if mode==1:
        if not sure or t>52:return False
        if m==3:return p+c>.55
        if m==5:return b<.5
        if m==9:return p>.62 and q[3]<.2 and g<.09
        if m==7:return p>.41 and g<.125 and q[3]<.25
        if m==6:return p+c>.66 and g<.11 and q[3]<.29
        return p>.48 and g<.11 and q[3]<.29
    if mode==2:
        return gate(m,t,q,s,bad,strong,1)or high and bad>=1 and t>=29
    if mode==3:
        if gate(m,t,q,s,bad,strong,1):return True
        return max(p,c)>.56 and q[3]<.38 and g<.15 and r<.095 and b<.25 and bad>=1
    if mode==4:
        return (sure or r<.13 and bad>=1)and p+c>.56 and b<.32 and g<.18 and q[3]<.44
    if mode==5:
        return (sure or high)and b<.40 and g<.26 and q[3]<.43
    if mode==6:
        return (sure or r<.135 and bad>=2 or high)and p>.40 and g<.17 and q[3]<.33 and b<.35
    if mode==7:
        return sure and (b<.30 and c<.3 and g<.25 and p>.33) or high and bad>=1
    if mode==8:
        return sure and p>.71 and g<.065 and q[3]<.24 and b<.16
    if mode==9:
        return sure and b<.44 and p+c>.36 and g<.2
    if mode==10:
        return sure and b<.55 or high and bad>=2
    if mode==11:
        return sure and g>.54 and r<.08 and b<.23
    return False
