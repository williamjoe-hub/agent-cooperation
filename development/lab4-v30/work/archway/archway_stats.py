from archway_diag import *
from collections import defaultdict,Counter
def cat(name):
    return 'ppo' if name.startswith('live') else 'pg' if name.startswith('pg') else name[:6] if name.startswith('spar') else name if name in ('supply-1-168',) else 'cold' if name.startswith(('scratch','serve','wide')) else 'bc+rule'
def calc():
    categories=defaultdict(Counter);moves=defaultdict(Counter);jams=defaultdict(Counter)
    for key,g,h in load():
        ds,name,i,j=key
        c=cat(name);stats=categories[c];stats['n']+=1;stats['orders']+=h[:,10].sum()
        pp=h[:,0]//4;qq=h[:,1]//4
        for pos,site in ((10,'onion'),(16,'goal'),(52,'plate'),(49,'gate'),(40,'chute')):
            held=(h[:,2]==(9 if pos==16 else 1)) & ((h[:,4:6].min(axis=1)<21) if pos==52 else (h[:,4:6].min(axis=1)>20)if pos==10 else True)
            recent=np.cumsum(np.r_[0,h[:,3]!=h[:,9]])
            still=recent[1:]==recent[np.maximum(np.arange(400)-17,0)]
            for idx in np.where(held&(qq==pos)&still)[0]:
                if idx>=399:continue
                p=pp[idx];q=qq[idx];qnext=qq[idx+1]
                moves[c,site][p if p in (10,11,19,20,15,25) else -1,qnext]+=1
            for a,b in chain(held&np.isin(qq,[pos,pos+1,pos+9]if pos in (10,) else[pos])):
                if b-a>=8:
                    stats[site]+=b-a;stats[site+'N']+=1
                    if b-a>=20:stats[site+'20']+=b-a
            for a,b in chain((qq==pos)&held):
                if b-a>=8:
                    jams[c,site][h[a,3],h[a,1]%4]+=b-a
    for c,v in categories.items():
        print('%15s %3d %4.2f '%(c,v['n'],v['orders']/v['n']),[(s,round(v[s]/v['n'],1),round(v[s+'20']/v['n'],1),int(v[s+'N']))for s in ('onion','goal','plate','gate','chute')])
        print('  onion ',[(int(p),[v[p,r] for r in(10,11,19)]) for v in [moves[c,'onion']] for p in (11,19,20,-1)],'jam',[(tuple(map(int,k)),int(n))for k,n in jams[c,'onion'].most_common(3)])
        if moves[c,'goal']:print('  goal  ',[(int(p),[v[p,r] for r in(16,15,25)]) for v in [moves[c,'goal']] for p in (15,25,-1)])
if __name__=='__main__':calc()
