"""Pair each frozen joint policy against itself with an independent cold start per role.

The first role computes a predicted joint move. Its peer is then run after
clearing caches, and must reproduce all 6,400 pairs from the observed board.
"""
from screen25 import *
from copy import copy
from collections import Counter
import inspect

def inputs(j,hold=False):
    m=(22840001+1013*j if hold else 22000091+1009*j)
    ss=[(22920007+477*j+13*v if hold else 22090201+1297*j+29*v)for v in range(16)]
    assert 22000000<=min(*ss,m)and max(*ss,m)<23000000
    spec=generate(F[j%5],m)
    episodes=[initial(spec,s)for s in ss]
    for obs in episodes[1::2]:obs['players'].reverse()
    return spec,ss,episodes

def run(template,Policy,j,role,hold=False,prior=None,verbose=False):
    clear();power()
    class Probe(Policy):
        def pair(self,obs):
            actions=super().pair(obs)
            self.pair_seen=tuple(actions)
            return actions
    submission.Team=Probe
    spec,ss,episodes=inputs(j,hold)
    k=kitchen(episodes[0])
    assert not template.library.get(tuple(map(tuple,episodes[0]['objects'])))
    ctrl=session(template,ss,role)
    zs=[encode(k,o)for o in episodes];obs=episodes
    cpu=[];wall=[];ram=[];orders=[[]for _ in ss];code=[]
    for t in range(400):
        c=time.process_time();u=time.perf_counter()
        move=ctrl.act_batch(obs)
        wall.append(time.perf_counter()-u);cpu.append(time.process_time()-c)
        ram.append(mem()[2])
        if ram[-1]>1185:raise RuntimeError(('memory',j,role,t,mem()))
        if verbose and (t<68 or cpu[-1]>.4):print('tick',j,role,t,round(cpu[-1],4),round(wall[-1],4),mem(),flush=True)
        frame=[]
        for i,(a,e)in enumerate(zip(move,ctrl.sessions)):
            assert e.active and e.plan is None
            x,y=e.team.pair_seen
            assert type(a)is int and a==(x,y)[role] and 0<=x<6 and 0<=y<6
            z,d=step(k,zs[i],x,y)
            assert z==e.expected
            frame.append(6*x+y)
            if d:orders[i].extend([t+1]*d)
            zs[i]=z
        code.append(bytes(frame))
        if prior is not None:assert code[-1]==prior[t],(j,t,role)
        obs=[decode(k,z,t+1)for z in zs]
    score=list(map(len,orders));digest=hashlib.sha256(b''.join(code)).hexdigest()
    summary=dict(score=score,orders=orders,digest=digest,cpu=cpu,wall=wall,ram=ram,total=sum(cpu),peak=max(cpu),tick=cpu.index(max(cpu)),rss=mem(),peakram=max(ram))
    print('cold',j,F[j%5],Policy.__module__,role,sum(score)/16,'CPU',round(sum(cpu),2),'peak',round(max(cpu),3),'at',summary['tick'],'late',round(max(cpu[13:]),3),'wall',round(sum(wall),1),'mem',max(ram),flush=True)
    return summary,code

def trial(template,mod,j,hold,reference='prior',verbose=False,roles='both'):
    if reference=='prior':
        stored=json.loads((WORK/'chef25_dev.json').read_text())['cases'][str(j)]
        old=stored['base']
        with np.load(WORK/'dev'/f'{j}.npz')as batch:prior=[row.tobytes()for row in batch['a']]
    else:
        old,prior=run(template,Basic,j,0,hold,verbose=verbose)
        if reference=='cold':
            alt,_=run(template,Basic,j,1,hold,prior,verbose)
            assert old['score']==alt['score']
            old['role1']={k:v for k,v in alt.items()if k in ('total','peak','tick','peakram','digest')}
    new,code=run(template,mod.Team,j,0,hold,verbose=verbose)
    if roles=='both':
        alt,_=run(template,mod.Team,j,1,hold,code,verbose)
        assert new['score']==alt['score']
        new['role1']={k:v for k,v in alt.items()if k in ('total','peak','tick','peakram','digest')}
    delta=[a-b for a,b in zip(new['score'],old['score'])]
    assert min(delta)>=0,(j,old['score'],new['score'])
    first=[next((t for t,(a,b)in enumerate(zip(prior,code))if a[i]!=b[i]),400)for i in range(16)]
    print('compare',j,'delta',sum(delta),'first',min(first),'gain',sorted(Counter(delta).items()),flush=True)
    return dict(j=j,f=F[j%5],base=old,new=new,delta=delta,first=first)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('module')
    parser.add_argument('label')
    parser.add_argument('--which',default='')
    parser.add_argument('--start',type=int,default=0);parser.add_argument('--stop',type=int,default=5)
    parser.add_argument('--roles',default='both',choices=('both','left'))
    parser.add_argument('--reference',default='prior',choices=('prior','cold','joint'))
    parser.add_argument('--hold',action='store_true')
    parser.add_argument('--verbose',action='store_true')
    parser.add_argument('--pin',action='store_true')
    opt=parser.parse_args()
    if opt.pin:pin()
    if opt.hold:assert opt.reference!='prior'
    mod=importlib.import_module(opt.module)
    base=check();dst=WORK/(opt.label+'.json')
    data=json.loads(dst.read_text())if dst.exists()else dict(base=base,module=opt.module,held=opt.hold,cases={})
    assert data['base']==base and data['module']==opt.module and data['held']==opt.hold
    template=submission.Agent(BASE)
    ids=range(opt.start,opt.stop)if not opt.which else map(int,opt.which.split(','))
    for j in ids:
        if str(j)in data['cases']:continue
        r=trial(template,mod,j,opt.hold,opt.reference,opt.verbose,opt.roles)
        data['cases'][str(j)]=r
        dst.write_text(json.dumps(data))

