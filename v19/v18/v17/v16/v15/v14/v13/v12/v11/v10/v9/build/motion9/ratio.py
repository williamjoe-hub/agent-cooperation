from stats import *
from dev import *
def irrational(k,seq):
    cnt=tot=0
    last=None
    for idx,(s,q,h,g,ts,items,a,b,*_) in enumerate(seq):
        if last is None:last=(q*4+b%4);continue
        pos=q*4+(last%4) if b>3 else k.moves[last][b]
        if idx+1<len(seq):pos=seq[idx+1][1]*4+pos%4
        relevant=k.onions+k.plates+tuple(c for c,x in items) if g==1 else k.goals if g==9 else tuple(p for p,t in zip(k.pots,ts) if (g==3)==(t>20))
        dist=lambda x,y:abs(x//k.w-y//k.w)+abs(x%k.w-y%k.w)
        if relevant and dist(q,s)>=3:
            if g in (3,5):relevant+=tuple(x for x in k.counters if x not in dict(items))
            ineff=min(k.dist[c][pos]-k.dist[c][last] for c in relevant)>=0
            if g==5 and min(ts)>0 or b==5:ineff=False
            tot+=1;cnt+=ineff
        last=pos
    return cnt,tot,cnt/max(tot,1)
for p in ('neural','plain','shared','team'):
    A=[]
    for r in rows(['first']):
        if r['name']!=p:continue
        k=kitchen(initial(generate(r['f'],r['g']),137))
        for seq in r['frames']:A.append(irrational(k,seq))
    print(p,*[[round(sorted(u)[v],2) for v in (3,16,32,48,60)]for u in zip(*A)])
