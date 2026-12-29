"""Check disconnected-family headroom by independent producer and burner lower bounds."""
from oracle25 import *
from supply25 import price,search,realize,join,supported,objective

def estimate(j):
    power()
    k,row,spec,A,B=development(j)
    assert k.bridge and supported(k)
    scores=row['base']['score']
    targets=sorted(set(x+1 for x in scores))
    improvement={t:[0]*16 for t in (2,8,12,16,20)}
    claims=[]
    T=time.process_time()
    for n in targets:
        lower,params=price(k,n,0,5)
        claims.append((n,round(float(lower),2)))
        if lower>400:continue
        jobs=[search(k,n,cap)for cap in (2,3)]
        for v,old in enumerate(scores):
            if n!=old+1:continue
            first=tuplez(row['initial'][v]);states=[first]
            acts=[divmod(x,6)for x in A[:,v].tolist()]
            for ab in acts[:20]:states.append(step(k,states[-1],*ab)[0])
            for t in improvement:
                for plan in jobs:
                    if join(k,states[t],tuple(acts[t:]),states[2],plan,400-t,n):improvement[t][v]=1;break
    print(j,sum(scores)/16,'bound',claims,'gain',{t:sum(r)for t,r in improvement.items()},'time',round(time.process_time()-T,2),'mem',mem(),flush=True)
    return dict(scores=scores,bounds=claims,gain=improvement)
if __name__=='__main__':
    data={}
    for j in range(4,50,5):
        clear()
        data[j]=estimate(j)
        (WORK/'supplyinspect.json').write_text(json.dumps(data))

