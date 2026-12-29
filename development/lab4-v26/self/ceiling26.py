from setup26 import *
from collections import defaultdict
def data():
    q=defaultdict(list)
    for s in ('preset','extra','lag','mix0dual','mix50dual','exch','exch2','all50thin','reach0thin','one0thin'):
        for name,r in json.loads((WORK/f'{s}.json').read_text()).items():
            if 'delta'not in r:continue
            q[r['j']].append(r)
    return q
def best(r,t):
    z=r['delta']
    tick=min(map(int,z),key=lambda i:abs(i-t))
    return np.asarray(z[str(tick)])
def last():
    return {int(name):d for f in ('cruise26_0_50','cruise26_50_100')for name,d in json.loads((WORK/f'{f}.json').read_text()).items()}
def run():
 q=data()
 cur=last()
 print("board tested t0 8 16 25 36 45 55 60 70 current")
 for j,samples in sorted(q.items()):
    vals=np.array([np.max([best(r,t)for r in samples],axis=0).clip(min=0) for t in (0,8,16,25,36,45,55,60,70)])
    totals=list(map(int,vals.sum(axis=1)))
    new=sum(cur[j]['delta'])
    if totals[0]<=new and totals[4]<=new:continue
    print(j,len(samples),*totals,new,'best',[(r['method'],r['states']//1000,int(best(r,8).sum()))for r in sorted(samples,key=lambda r:-best(r,8).sum())[:2]])
 for i in (0,1,2,3):
    print(i,[(t,sum(np.max([best(r,t)for r in samples],axis=0).clip(min=0).sum()for j,samples in q.items()if j%5==i))for t in (0,8,16,25,36,45,55)])
if __name__=='__main__':run()

