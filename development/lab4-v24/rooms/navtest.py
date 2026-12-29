"""Collect paired navigation disagreements in observed multiroom trajectories."""
from pathlib import Path
import sys,json,numpy as np
from bench import D, public, initial, kitchen
from sense24 import alternatives

def signals(k,tr):
    f=np.zeros(12)
    rows=[]
    n=0
    for t,row in enumerate(tr):
        s,q,h,g,ps,it,u,v,n0,tag,pb,like=row
        if t>0:
            a,b,w,c,p,items,x,y,*rest=tr[t-1]
            acts=(5,) if c!=g else (q%4,) if b!=q else ()
            if acts:
                n+=1
                d=alternatives(k,b)
                fill=tuple(c for c,tim in zip(k.pots,p) if tim>20)
                cook=tuple(c for c,tim in zip(k.pots,p) if tim<=20)
                if c==1:sites=(k.onions if fill else ())+ (k.plates if cook else ()) + tuple(a for a,z in items)
                elif c==9:sites=k.goals
                elif c==3:sites=fill
                else:sites=cook
                if sites:
                    nav=any(d[w][0] in acts for w in sites)
                    walk=any(d[w][1] in acts for w in sites)
                    j=(1,3,5,9).index(c)*3
                    f[j]+=nav and not walk
                    f[j+1]+=walk and not nav
                    f[j+2]+=not nav and not walk
        if t in (24,64,139,225,370):
            scores=like or [0.]*6
            probs=pb or [1/7]*7
            rows.append([t,n,*f,*probs,*scores])
    return rows
def report(spec):
    k=kitchen(initial(public()[9],0))
    cache=D/'signals'
    cache.mkdir(exist_ok=True)
    for group in spec:
        tag,*names=group.split(',')
        for name in names:
            file=cache/f'{tag}-{name}.npy'
            if file.exists():rows=np.load(file,allow_pickle=False)
            else:
                rows=[]
                for f in (D/tag).glob(name+'-lane.t*.json'):
                    traj=json.loads(f.read_bytes())
                    rows.extend(signals(k,tr) for tr in traj)
                if not rows:continue
                rows=np.asarray(rows)
                np.save(file,rows)
            print(name,len(rows),flush=True)
            for j in (1,4):
                a=rows[:,j];b=a[:,2:14].reshape(len(a),4,3);rate=b.sum(1);p=a[:,14:21];x=a[:,21:]
                print(int(a[0,0]),'nav',b.mean(0).round(1).tolist(),'dist',np.count_nonzero(rate[:,1]>rate[:,0]+2),'p',np.round(p.mean(0),2).tolist(),'d',np.round((x[:,4]-np.max(x[:,[3,5]],axis=1)).mean(),2),flush=True)
if __name__=='__main__':report(sys.argv[1:])
