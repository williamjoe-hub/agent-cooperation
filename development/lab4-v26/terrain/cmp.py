"""Inspect paired whole-episode deltas and bootstrap by independently generated map."""
from pathlib import Path
import pickle,zlib,sys,statistics,random
from collections import defaultdict,Counter
from math import sqrt
ROOT=Path("samples")
def read(p):return pickle.loads(zlib.decompress(p.read_bytes()))
def kind(who):
    if who in ('balanced','patient','delivery'):return 'rule'
    if who in ('adjusted','fixed','broad','decisive')or who.startswith("pro"):return 'mlp'
    return 'raw' if who in ('glow','jasper','quartz','sky','bronze','drift') else 'task'
def paired(tag,base='v25',select=lambda d:True):
    for p in sorted((ROOT/tag).glob('*.dat')):
        other=ROOT/base/p.name
        if not other.exists():continue
        a=read(other);b=read(p)
        if not select(b):continue
        assert a['layout']==b['layout'] and a['who']==b['who'] and a['n']==b['n']
        for v,(x,y)in enumerate(zip(a['scores'],b['scores'])):
            yield a['j'],a['layout']['family'],a['who'],v,a['n'],x,y,(a['decision'],b['decision'],a['peak'],b['peak'],sum(a['cpu']),sum(b['cpu'])),sum(c[6]!=d[6]for c,d in zip(a['traces'][v],b['traces'][v]))
def stats(tag,base='v25',select=lambda d:True,limit=0,details=False):
    scores=defaultdict(list);orders=defaultdict(list);msec=defaultdict(list)
    total=Counter();changed=Counter()
    for j,m,p,v,n,x,y,t,count in paired(tag,base,select):
        typ=kind(p)
        keys=[tag,m,typ]
        if details:keys.extend([typ+' '+m,'#'+p])
        for k in keys:
            scores[k].append((x,y));total[k]+=1;changed[k]+=int(count>0)
            msec[k].append((t[0]/(2*n),t[1]/(2*n),t[2],t[3],t[4]/(2*n),t[5]/(2*n)))
        orders[(j,m,p)].append((x,y,count))
    for k in scores:
        rows=scores[k];N=len(rows)
        x=sum(i for i,j in rows);y=sum(j for i,j in rows)
        s=[j-i for i,j in rows]
        t=msec[k];o,p=zip(*[(a,b)for a,b,*_ in t])
        print(f'{k:17} {N:4} {x/N:6.3f} => {y/N:6.3f} {(y-x)/N:+6.3f} ({y-x:+4}) changed {changed[k]:3} W/L {sum(v>0 for v in s):3}/{sum(v<0 for v in s):3} sec {sum(p)/N:5.3f} cpu {sum(z[5]for z in t)/N:5.3f} peak {max(z[3]for z in t):5.3f}')
    extremes=sorted((sum(y-x for x,y,c in vals),key) for key,vals in orders.items())
    if limit:
        for delta,key in extremes[:limit]+extremes[-limit:]:
            d,m,p=key
            print(f'{d:4} {m:12} {p:10} {delta:+3}',orders[key])
    if len(orders)>=5 and details:
        units=defaultdict(list)
        for (j,m,p),vals in orders.items():
            units[j].extend(y-x for x,y,c in vals)
        rng=random.Random(28831592)
        U=[sum(v)/len(v)for v in units.values()]
        boot=sorted(sum(rng.choices(U,k=len(U)))/len(U)for t in range(10000))
        print('avg order per map',round(sum(U)/len(U),4),'CI95',round(boot[249],3),round(boot[9750],3),'n',len(U))
if __name__=='__main__':
    stats(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'v25',limit=int(sys.argv[3])if len(sys.argv)>3 else 0,details='details'in sys.argv)

