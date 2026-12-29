"""Independent weak-partner sweeps. Only the responder or post-divergence path changes."""
from pathlib import Path
import os,sys,time,json,argparse,hashlib,zipfile
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
R=D.parents[1]
V=R/'v11' if (R/'v11').is_dir() else R.parent/'lab4-v11'
if not V.exists():V=R/'v10'
sys.path[:0]=list(map(str,[R/'base',R/'src',V/'build']))
for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
from core import kitchen
from dynamics import initial,decode,step,encode
from submission import Agent,Episode
from responder import Responder
from arena.maps import generate
if (V/'build/lab11.py').exists():from lab11 import peer
else:from lab10 import peer
import numpy as np
import solo12
maps=json.loads((R/'public-maps.json').read_bytes())
orig=Responder.policy
def variant(self,z,h):
    action=None if Responder.trial==0 else solo12.apply(self,z,h,Responder.trial)
    if action is None:return orig(self,z,h)
    self.count12=getattr(self,'count12',0)+1
    return action
Responder.policy=variant
def setup():
    global ag
    ag=Agent(R/'base')
def one(job):
    layout,partner,c=job
    m=maps[int(layout)]if layout.isdigit() else generate({'o':'open','b':'bottleneck','m':'multiroom'}[layout[0]],int(layout[1:]))
    k=kitchen(initial(m,1))
    name=partner.split('_')[0]
    if name in ('steps','helper','rider'):
        sys.path.insert(0,str((V/'v10' if (V/'v10').exists() else R.parent/'lab4-v10')/'build'))
        from lab10 import peer as previous_peer
    else:previous_peer=peer
    pt=previous_peer(name) if name not in ('idle','wander')else None
    results=[]
    tick=time.perf_counter()
    for mode in c.modes:
        Responder.trial=mode
        rounds=[]
        for i in (0,1):
            seed=c.seed+int(layout.strip('obm'))*4000
            rng=np.random.default_rng(seed+1355+i*100)
            seeds=[seed+l for l in range(c.n)]
            obs=[initial(m,s)for s in seeds]
            for x in obs[1::2]:x['players'].reverse()
            z=[encode(k,x) for x in obs]
            ag.reset([x+i+101 for x in seeds],i)
            if pt:pt.reset([x-i+102 for x in seeds],1-i)
            score=[0]*c.n;no=[0]*c.n;work=[0]*c.n
            noise=partner.split('_')[1]if '_'in partner else ''
            gates=rng.random((400,c.n))
            acts=rng.integers(0,6,size=gates.shape)
            stages=rng.random((24,c.n))
            elapsed=peak=0.
            for t in range(400):
                ts=time.perf_counter()
                ans=ag.act_batch(obs)
                now=time.perf_counter()-ts;elapsed+=now;peak=max(peak,now)
                other=pt.act_batch(obs)if pt else [4]*c.n
                for l,u in enumerate(z):
                    act=int(other[l]);g=gates[t,l];a=int(acts[t,l])
                    if name=='wander':act=a
                    if noise=='daze' and g<.58:act=a
                    if noise=='idle' and stages[t//20,l]<.58:act=4
                    if noise=='weak' and stages[t//20,l]<.62:act=a if g<.55 else 4
                    if noise=='noisy' and g<.18:act=a
                    if noise=='mess' and g<.28:act=a if g<.12 else 4
                    if noise=='break' and stages[t//20,l]<.29:act=4
                    if noise=='slow' and g<.57:act=4
                    if noise=='drift' and g<.37:act=a
                    w,r=step(k,u,*((act,ans[l])if i else(ans[l],act)))
                    z[l]=w;score[l]+=r;no[l]+=u==w;work[l]+=u[3-i]!=w[3-i];obs[l]=decode(k,w,t+1)
            for l in range(c.n):
                e=ag.sessions[l].response
                rounds.append(dict(seed=seeds[l],role=i,score=score[l],stagnant=no[l],partner_events=work[l],extra=getattr(e,'count12',0),duration=elapsed,peak=peak))
        results.append(dict(mode=mode,games=rounds))
    out=dict(layout=layout,partner=partner,results=results,seconds=time.perf_counter()-tick)
    print(layout,partner,*[sum(r['score'] for r in row['games']) for row in results],round(out['seconds'],1),flush=True)
    with open(D/(c.tag+'.jsonl'),'a')as f:f.write(json.dumps(out)+'\n')
    return out
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--maps',nargs='+',default=['5','7','9'])
    ap.add_argument('--peers',nargs='+',default=['idle','wander','drift_daze','drift_idle','team_weak','team_slow'])
    ap.add_argument('--n',type=int,default=3)
    ap.add_argument('--seed',type=int,default=5371214)
    ap.add_argument('--modes',type=int,nargs='+',default=[0])
    c=ap.parse_args()
    (D/(c.tag+'.jsonl')).write_text('')
    with ProcessPoolExecutor(4,initializer=setup) as ex:rows=list(ex.map(one,[(l,p,c)for p in c.peers for l in c.maps]))
    (D/(c.tag+'.json')).write_text(json.dumps(dict(config=vars(c),rows=rows,base=hashlib.sha256((R/'base/oj.zip').read_bytes()).hexdigest())))


