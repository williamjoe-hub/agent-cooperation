"""Replay independent two-cook score and action checks with a clean import path."""
from b26 import *
from copy import copy
import hashlib
def run(tag,n=12):
    if tag!='base':
        assert os.getenv('PACKED') and SRC==W/'site'
    else:
        assert not os.getenv('PACKED') and SRC==W.parent/'base'
    tic=time.perf_counter();cpu=time.process_time()
    a=submission.Agent(SRC);b=copy(a)
    totals=[]
    runs=[]
    peak=0.
    points=[]
    k=kitchen(initial(public()[9],31453))
    for r in range(4):
        if available()<4200:guard(4200)
        seeds=[855700144+1571*(n*r+j)for j in range(n)]
        obs=[initial(public()[9],s)for s in seeds]
        for o in obs[1::2]:o['players'].reverse()
        z=[encode(k,o)for o in obs]
        a.reset([s+1 for s in seeds],0);b.reset([s+2 for s in seeds],1)
        actions=np.empty((2,n,400),'u1')
        score=np.zeros(n,int);diverged=False
        for t in range(400):
            for ix,actor in enumerate((a,b)):
                home=time.perf_counter()
                batch=actor.act_batch(obs)
                peak=max(peak,time.perf_counter()-home)
                actions[ix,:,t]=batch
                assert all(0<=u<6 for u in batch)
            for j,v in enumerate(z):
                u,w=map(int,actions[:,j,t])
                y,d=step(k,v,u,w);score[j]+=d
                z[j]=y;obs[j]=decode(k,y,t+1)
        took=sum(getattr(e,'room26',None) is not None and e.room26.kind is not None for e in a.sessions+b.sessions)
        assert not took,took
        runs.append(hashlib.sha256(actions.tobytes()).hexdigest())
        points.extend(score.tolist())
        print('self',tag,r,round(score.mean(),4),round(peak,5),flush=True)
    doc=dict(actions=runs,episodes=len(points),points=points,mean=float(np.mean(points)),cpu=time.process_time()-cpu,peak=peak,wall=time.perf_counter()-tic)
    out=W/'checks';out.mkdir(exist_ok=True)
    if tag!='base':
        old=read(out/'self_base.json')
        assert old['actions']==runs and old['points']==points
        doc['exact']=True
    save(out/('self_'+tag+'.json'),doc)
    print('finished',doc,flush=True)
if __name__=='__main__':guard(4200);run(sys.argv[1])
