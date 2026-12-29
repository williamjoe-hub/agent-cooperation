"""Offline regression of direct router wiring, per-match reset and a 16-game batch."""
from pathlib import Path
from assay import D,R,partner,read,save,public,memory
from registration import prepare
from lab24 import freeze
import copy,sys,hashlib,numpy as np,time
root=R/'candidates'/'delta'/'src'
sys.path[:0]=[str(D/'supper'/'agent'),str(root)]
from submission import Agent,Episode
from core import kitchen
from dynamics import initial,encode,decode,step
import router24,tureen24

def controller():
    # Materialize the two recommended replacements in an isolated offline module namespace.
    src=Path(router24.__file__).read_text(encoding='utf8')
    a='move=brigade24.action(e,obs,gate)'
    b="return s.sent(lane24.choose(e,obs,old,lane24.load(root/'novel.npz'),s.prob))"
    assert src.count(a)==src.count(b)==1
    src='import tureen24\n'+src.replace(a,'move=tureen24.action(e,obs,gate,brigade24.action(e,obs,gate))')
    src=src.replace(b,"return s.sent(tureen24.choose(e,obs,lane24.choose(e,obs,old,lane24.load(root/'novel.npz'),s.prob)))")
    ns=vars(router24).copy()
    exec(compile(src,'<offline router check>','exec'),ns)
    return ns['control']

def match(agent,name,m,role,seeds,expected=None):
    cm=public()[m];k=kitchen(initial(cm,2))
    agent.reset([s+role+1 for s in seeds],role)
    if name=='self':
        other=copy.copy(agent)
        other.reset([s+2-role for s in seeds],1-role)
    else:
        other=partner(name,[s+2-role for s in seeds],1-role)
    obs=[initial(cm,s)for s in seeds]
    for o in obs[1::2]:o['players'].reverse()
    digest=hashlib.sha256()
    z=[encode(k,o)for o in obs];orders=[0]*len(z)
    peak=elapsed=0.;active=count=0
    for t in range(400):
        tic=time.perf_counter()
        us=agent.act_batch(obs)
        span=time.perf_counter()-tic
        elapsed+=span;peak=max(peak,span)
        vs=other.act_batch(obs)
        for j,(u,v)in enumerate(zip(us,vs)):
            assert 0<=u<6 and 0<=v<6
            row=z[j];y,r=step(k,row,*((v,u)if role else(u,v)))
            if expected is not None:
                line=expected[j][t]
                assert line[6:9]==[u,v,r],(j,t,line[6:9],u,v,r)
            e=agent.sessions[j]
            active+=int(bool(e.active))
            count+=int(hasattr(e,'tureen24'))
            digest.update(bytes((u,v,r)))
            orders[j]+=r;z[j]=y;obs[j]=decode(k,y,t+1)
    r=dict(name=name,map=m,n=len(z),role=role,seconds=round(elapsed,5),batch=round(peak,5),
           digest=digest.hexdigest(),calls=count,active=active,orders=sum(orders),commit_mib=memory()[2])
    print(r,flush=True)
    return r

def main():
    prepare();freeze(root)
    original=router24.control;modified=controller()
    bench=[];agent=Agent(root)
    seeds=[8276183+23941*j for j in range(16)]
    for name in ('pg24_12','delivery','scratch-1-96'):
        router24.control=modified
        bench.append(match(agent,name,9,0,seeds))
    for m in (9,7):
        router24.control=original
        a=match(agent,'self',m,0,seeds[:4])
        router24.control=modified
        b=match(agent,'self',m,0,seeds[:4])
        assert a['digest']==b['digest']
        bench.extend((a,b))
    router24.control=modified
    replay=read(D/'gallery'/'pg24_12-supper.t0.json')
    saved=read(D/'gallery'/'pg24_12-supper.json')['seeds']
    x=match(agent,'pg24_12',9,0,saved,replay)
    y=match(agent,'pg24_12',9,0,saved,replay)
    assert x['digest']==y['digest']
    bench.extend((x,y))
    save(D/'supper'/'integrity.json',bench)
    assert all(q['seconds']<120 and q['batch']<5 for q in bench)
if __name__=='__main__':main()
