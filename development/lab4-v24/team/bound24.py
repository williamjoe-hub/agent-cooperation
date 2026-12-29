from kit24 import *
from functools import lru_cache
from itertools import product
def work(k):
    # Costs of circular segments from O or B through one P and possibly serving to station O or B.
    O,B,G=k.onions[0],k.plates[0],k.goals[0]
    ends={p:[u for u,d in k.dist[p].items() if d==1]for p in (O,B,G,*k.pots)}
    @lru_cache(None)
    def distance(u,v):
        d={v:1};q=[v];directions=(-k.w,k.w,1,-1)
        v0=v//4;end=v0
        start=u//4
        if start==end:return (1 if u==v else 2)
        q=[start];seen={start:0}
        for p in q:
            for i,m in enumerate(k.moves[p*4][:4]):
                c=m//4
                if c not in seen:
                    seen[c]=seen[p]+1;q.append(c)
                    if c==end:return seen[c]+2
        return 1000
    def cost(src,p,c):
        path=[src,p]+[G]*(src==B)
        return min(sum(distance(v,w) for v,w in zip(route,route[1:]))+k.dist[c][route[-1]]
                   for route in product(*(ends[u] for u in path)))
    rows=[]
    for p in k.pots:
        a,b,c,d=(cost(u,p,v)for u,v in product((O,B),repeat=2))
        approx=min(3*a+d,2*a+b+c)
        rows.append((approx,a,b,c,d))
    return rows
if __name__=='__main__':
    for f in ('multiroom','ring','bottleneck','open'):
        for i in range(14):
            rec=prev(f,i%6 if i<6 else i-6,i<6)
            k=kitchen(initial(rec['layout'],0))
            costs=work(k)
            avg=sum(rec['new'])/len(rec['new'])
            low=760/min(v[0]for v in costs)
            print('%s %2d %5.2f %5.2f %+5.1f'%(f,i,avg,low,low-avg),costs[0][0],costs[1][0],min(k.pot_cost.values()))
