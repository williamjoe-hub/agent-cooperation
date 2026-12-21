"""Local sensitivity sweep and compact paired validation on the frozen V7-S."""
import json,sys,os,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
H=D.parent/'handoff8'
sys.path.extend([str(H),str(D.parent)])
from trial import *
from trial import D as other
D=Path(__file__).resolve().parent
from lab8 import peer
from tune import Greedy
import relay_handoff as original

def alter(ep,z,t,mode):
    if mode==0:return
    if 12<=mode<=20:
        from remedy import remedy
        return remedy(ep,z,t,mode)
    if mode==88:return original.response(ep,z,400-t)
    if mode in (30,31,32,33):
        import variants
        return variants.response(ep,z,400-t,mode)
    if mode==99:
        import relay_fixed
        return relay_fixed.response(ep,z,400-t)
    a=ep.response
    hand=z[3-ep.role]
    if not hasattr(a,'lasta'):
        a.lasta=1;a.lastt=0;a.service=0;a.pacing=False;a.failed=False;a.lastpick=0;a.expires=0
    if a.lasta!=hand:
        a.lastt=t
        if a.lasta==9:a.service=t
        a.lasta=hand
    timer=t-a.service
    wait=t-a.lastt
    if a.failed:return
    need=sum(max(0,x-20) for x in z[4])
    count=(hand==3)+sum(v==3 for c,v in z[5] if c in ep.k.bridge)
    hazard=count>=need and hand!=9 and min(z[4])<=20
    if mode in (7,8,9):
        if not a.pacing and (a.acc<14 or min(a.scores)<=.12*a.acc):return
        if not a.pacing and hazard:
            if mode==9 and not a.special:return
            if mode==8 and a.generic.error<.15:return
            a.pacing=True
            a.expires=t+8
        if a.pacing and not hazard and t>=a.expires:
            a.pacing=False;a.reset_motion()
    elif not a.pacing:
        activate={1:wait>=8,2:wait>=11 or timer>=44,3:wait>=6 and min(z[4])==0,4:a.special and a.generic.error>.12 and a.acc>=20,5:min(a.scores)>.18*a.acc and a.acc>=24,6:timer>=47,10:hand==3 and max(z[4])<=20,11:a.acc>=25 and min(a.scores)>.20*a.acc}[mode]
        if not activate:return
        a.pacing=True;a.expires=t
    elif t>=a.expires+34 and (timer>=43 or wait>=12):
        a.pacing=False;a.failed=True;a.reset_motion()
    if a.pacing:return original.response(ep,z,400-t)

def evaluate(job):
    name,versions,n,seed=job
    act=agent();m=maps([2])[0]
    scores=[];tr=[]
    for role in [0,1]:
        ids=[seed+r for r in range(role,n,2)]*len(versions)
        o=[initial(m,s) for s in ids]
        if role:
            for x in o:x['players'].reverse()
        k=kitchen(o[0])
        act.reset(ids,role);eps=[Episode(act,x) for x in o]
        p=Greedy(name) if name in ('delivery','patient','balanced') else peer(name)
        p.reset([s+200-100*role for s in ids],1-role)
        states=[encode(k,x) for x in o];score=[0]*len(ids)
        modes=[v for v in versions for _ in range(n//2)]
        for t in range(400):
            b=p.act_batch(o)
            for j,(z,ep,v) in enumerate(zip(states,eps,modes)):
                x=None
                if ep.expected is not None and (not ep.active or ep.expected!=z):
                    ep.active=False
                    x=alter(ep,z,t,v)
                if x is None:x=ep.act(o[j])
                if name=='plain' and j<n and n%2==0 and role==0:tr.append([j,t,z,x,b[j]])
                states[j],r=step(k,z,*((b[j],x) if role else (x,b[j])))
                score[j]+=r;o[j]=decode(k,states[j],t+1)
        scores.append(score)
    allscores=[item for pair in zip(*scores) for item in pair]
    if tr:(D/'diagnosis.json').write_text(json.dumps(tr))
    return dict(name=name,n=n,seed=seed,versions=versions,orders=[allscores[j*n:(j+1)*n] for j,_ in enumerate(versions)])
def run(label,vs,n,seed,partners):
    t=time.perf_counter()
    with ProcessPoolExecutor(3) as ex:
        for r in ex.map(evaluate,[(p,vs,n,seed) for p in partners]):
            (D/f"{label}_{r['name']}.json").write_text(json.dumps(r))
            print(label,r['name'],[round(sum(o)/n,2) for o in r['orders']],round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='dev':run('dev',[0,88,*range(1,12)],10,111243000,['plain','neural','team'])
    if sys.argv[1]=='rem':run('rem',[0,*range(12,21)],12,111243000,['plain','neural','team'])
    if sys.argv[1]=='refine':run('refine',[99,30,31,32,33],14,111243000,['plain','neural','team','flex','balanced','delivery'])
    if sys.argv[1]=='extra':run('extra',[30,32],24,111348000,['plain','neural','team','early','flex','hold','rush','delivery','balanced','patient'])
    if sys.argv[1]=='check':run('check',[0,99],24,111348000,['plain','neural','team','early','flex','hold','rush','delivery','balanced','patient'])



