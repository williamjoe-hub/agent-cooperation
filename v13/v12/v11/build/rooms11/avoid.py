from robust import journeys
from faster import track
from one import structure
from cross import predict
from dynamics import step
def fix(a,z,rem,mode,prior):
    i=a.i;j=1-i;k=a.k;g=a.generic
    s,q,h,v,ts,it=z[i],z[j],z[i+2],z[j+2],z[4],z[5]
    d,F,L=k.dist,k.first,k.link
    if not hasattr(a,'narrow11'):a.narrow11=0;a.prev11=None;a.mate11=0;a.seq11=[]
    y=a.prev11;a.prev11=z
    if y:
        a.narrow11=a.narrow11+1 if y[2:]==z[2:] else 0
        a.mate11=a.mate11+1 if y[j]//4==q//4 else 0
        if y[i+2]!=h or y[4:]!=z[4:]:a.seq11=[]
    if a.seq11:
        u,m=a.seq11[-1]
        if z[i]!=u or k.moves[s][m]//4==q//4:a.seq11.clear()
        else:return track(a,z,a.seq11.pop()[1])
    if (a.narrow11>=8 and a.mate11>=3 or a.narrow11>=15) and g.n>=12 and rem>25:
        if mode in (16,17) and h!=3:return prior(a,z,rem)
        if mode in (16,18) and a.narrow11<14:return prior(a,z,rem)
        routes=journeys(k,s,q//4)
        need=[p for p,t in zip(k.pots,ts) if t>20]
        hot=[p for p,t in zip(k.pots,ts) if t<=20]
        choices=(need if h==3 else hot if h==5 else k.goals if h==9 else
                 (k.plates if hot and v!=5 else k.onions+tuple(c for c,t in it if t==3)))
        options=[]
        for c in choices:
            for face,path in routes.get(c,()):
                val=len(path)
                if h==3:val+=(ts[k.pots.index(c)]-21)*2
                options.append((val,path,c))
        if options:
            _,path,c=min(options)
            if h==5 and ts[k.pots.index(c)]>0 and path[0]==5:return prior(a,z,rem)
            p=s
            for m in path[:6]:
                a.seq11.append((p,m));p=k.moves[p][m]
            a.seq11.reverse()
            return track(a,z,a.seq11.pop()[1])
    return prior(a,z,rem)
