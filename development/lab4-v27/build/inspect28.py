"""Compare service-rate and interaction conditions on common episode prefixes."""
from lockstep28 import *
def gate(x,v):
    t,side,bad,ll,strong,stall,still,jams,dry,moved,stock=x[:11];chef=x[11:20];staff=x[20:29];r,b,p,pg,cold=x[29:]
    t=int(t)
    if t not in (25,39,52,64,79):return False
    if strong or bad<max(2,.095*t) or bad>.36*t or r>.24 or b>.46:return False
    if chef[2] < (.148*t if t<=25 else .12*t):return False
    if v==0:return t==25
    if v==1:return t<=39 and side
    if v==2:return t==25 and p>.55
    if v==3:return (side and t==25 or not side and t in (25,39,52)) and p>.55 and moved>=.048*t
    if v==4:return t<=52 and p>.55 and moved>=.04*t
    if v==5:return t==25 and side and moved<6 and p>.32
    if v==6:return t==25 and side and p>.52
    if v==7:return t==25 and not side and moved>=1
    if v==8:return t>=39 and chef[4]>=1 and p>.54 and moved>=.042*t
    if v==9:return (t==25 and side and p>.48) or (not side and t in (39,52,64,79)and chef[4]>=1 and p>.44 and moved>=.041*t)
def report(net='pebble',at=2880,w=0):
    rows=[{}for i in range(10)]
    for st in ('chalk','stove'):
        x,g,n,y,s=view(st,2,net,at,w)
        for v,r in enumerate(rows):
            t=np.asarray([next((j for j,a in enumerate(ep)if gate(a,v)),len(T))for ep in x])
            d=s[t[:len(y)],np.arange(len(y))]-y
            for k in set(g):
                sel=g==k
                r[k]=int(sum(t[sel]<len(T))) if k in ('rule','bc')else int(sum(d[sel[:len(y)]]))
            r['lost']=r.get('lost',0)+int(sum(d+y==0)-sum(y==0))
    for v,r in enumerate(rows):print(v,*[r.get(n)for n in ['mid','hand','ppo','fresh','freshmid','lost','bc','rule']])
if __name__=='__main__':report()

