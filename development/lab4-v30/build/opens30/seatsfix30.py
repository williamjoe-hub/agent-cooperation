from meta30 import *
for m in (1,2,3,4):
 k,_=spec(m); sites=[(c%k.w,c//k.w)for c in k.counters if any(d==1 for d in k.dist[c].values())]
 p,t,at,*_=move_book(k,[(s,'ops')for s in sites])
 print(m,len(k.counters),len(sites),len(p),len(t),['%d%d'%s for s in sites])

