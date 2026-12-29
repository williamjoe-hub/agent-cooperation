"""Inspect useful timing and storage bottlenecks from an unconstrained solver."""
from exchange26 import exchanges
from lean26 import *
def run(case):
    j,n,mode=case
    k,row,spec,a=family(j)
    g=exchanges(k).copy();g.update(lines(k))
    setting=next(q for q,name in g.items()if name==n)
    tag='eth_'+n
    res=query(j,tag,setting,k,row,a,MODES[mode],1640000,(36,44,50,54),True)
    if 'delta'not in res:print('skip',case,res,flush=True);return
    path=WORK/'study'/f'{j}_{tag}.json';records=json.loads(path.read_text())
    if not records:print('none',case,flush=True);return
    poses={c:f'{c%k.w}{c//k.w}'for c in k.counters}
    allrows=Counter();lengths=Counter();chains=Counter()
    for rec in records:
        local=[]
        v,t=rec['v'],rec['t'];z=tuplez(row['initial'][v])
        for ab in a[:t,v].tolist():z,r=step(k,z,*divmod(ab,6))
        hands=list(z[2:4]);occupied=dict(z[5]);prev=[None,None];highest=[0]*6
        for tick,agent,c,item,s in rec['trace']:
            if c in poses:
                if item==1:
                    h=occupied.pop(c)
                    local.append(f'{agent}{poses[c]}-{h}')
                    hands[agent]=h
                else:
                    occupied[c]=item
                    local.append(f'{agent}{poses[c]}+{item}')
                    hands[agent]=1
            elif c in k.onions:hands[agent]=3
            elif c in k.plates:hands[agent]=5
            elif c in k.pots:hands[agent]=9 if item==5 else 1
            elif c in k.goals:hands[agent]=1
            now=(hands+list(occupied.values()))
            foods=now.count(3);dishes=now.count(5);soups=now.count(9)
            bound=[foods,dishes,soups,len(occupied),foods+dishes,foods+dishes+soups]
            highest=[max(x,y)for x,y in zip(highest,bound)]
            stock=tuple(sorted((poses[c],h)for c,h in occupied.items()))
            if stock:allrows[stock]+=1
        lengths[tuple(highest)]+=1
        chains[tuple(x[1:]for x in local if '+'in x)]+=1
    print('summary',case,res['geom'],'max',lengths.most_common(4),'stock',allrows.most_common(8),flush=True)
if __name__=='__main__':
 for arg in sys.argv[1:]:
    j,mode,n=arg.split('_',2)
    power();run((int(j),n,mode))


