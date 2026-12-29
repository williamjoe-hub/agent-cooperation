"""One-step transition fidelity on the development split."""
from bench24 import *
import beacon24
from collections import defaultdict,Counter
def diagnose():
    rows=defaultdict(list)
    for j,who in jobs('fit'):
        for name in who:
            path=file(j,name,2,'v22',0)
            if not path.exists():continue
            base=load(path);k=kitchen(initial(base['map'],0))
            for ix,tr in enumerate(base['traces']):
                i=ix//2
                l=beacon24.Log()
                hit=0;ctx=0;recent=[]
                for t,r in enumerate(tr):
                    if not t or tr[t-1][9]:continue
                    obs=r[:6]
                    n=obs
                    l.see(k,obs,i)
                    l.a=r[6]
                    if t<399:
                        a=l.forecast(k,n,1-i)
                        v,_=step(k,n,*((a,r[6])if i else(r[6],a)))
                        hit+=int(v==tr[t+1][:6])
                        ctx+=1
                    if t in (29,79,159,399):
                        rows[(group(name),t+1)].append((base['scores'][ix],l.error(),l.risk(),min(l.totals)/max(1,l.n),1-hit/max(1,ctx),l.faults/max(1,l.predicts),l.mode))
    for key,vals in sorted(rows.items()):
        xy=np.asarray([v[:-1] for v in vals])
        print(key,'score rule best-hand best-aggregate calibrated all',np.round(xy.mean(0),3))
        if key[1]==400:
            for h in (1,3,5,9):
                print(h,Counter(v[-1][h] for v in vals).most_common(4))
if __name__=='__main__':diagnose()

