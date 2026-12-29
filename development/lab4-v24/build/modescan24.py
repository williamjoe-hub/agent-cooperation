"""Test fixed archive behaviors under alternative episode-local classifier boundaries."""
from lab24 import *
import argparse
from allow24 import guard
from collections import Counter

def boot(src):
    sys.path.insert(0,str(src))
    from submission import Agent,Episode
    from core import kitchen
    from dynamics import initial,encode,decode,step
    import decide24 as de, router24 as hub, sense24 as st
    normal=Episode.act
    def run(e,o):
        m=e.surface24
        if mode=='real' or m not in (1,4,6,7):return normal(e,o)
        if e.active or not hasattr(e,'books24'):return normal(e,o)
        s=e.sense24;r=e.track24;z=encode(e.k,o)
        x=min(s.loss);t=r.t;prob=sum(s.prob[:3])
        if not hasattr(e,'bias24'):e.bias24=False;e.ctr24=Counter()
        gate=e.bias24
        if mode=='weak':
            gate=t>=11 and x<=.11*t
        elif mode in ('tight','relax'):
            if gate:
                gate=x<=.122*t+.9 and (prob>=.09 or x<=.070*t+.9 or t<=32)
            else:
                gate=t>=10 and x<=.08*t+.5 and (prob>.56 or t<16 and x==0)
        elif mode in ('cool','lock','persist'):
            if not gate:
                gate=t>=11 and x<=.10*t and (prob>=.65 or x<=.045*t)
            else:
                gate=x<=.129*t+1.0 and (t<38 or x<=.067*t+.3 or prob>=.26)
        elif mode=='pure':
            gate=t>=12 and x<=.089*t and prob>.68
        else:raise ValueError(mode)
        e.bias24=gate
        if not gate:
            e.ctr24['other']+=1
            return normal(e,o)
        # Intercept the learned controller after the common state estimators.
        g=16
        if m==4:
            if mode in ('lock','relax','persist'):
                delta=s.lp[1]-max(s.lp[0],s.lp[2])
                if delta>1.65:e.supplyMode24=15
                if delta<-.65:e.supplyMode24=16
                g=getattr(e,'supplyMode24',16)
            else:g=15 if s.lp[1]>max(s.lp[0],s.lp[2])+.5 else 16
        elif m!=6:return normal(e,o)
        n=de.decision(e,z,6,e.expert24[g],o['remaining'])
        if n is None or (s.frozen>=6 and mode not in ('weak','tight','relax','persist')):
            e.ctr24['missing']+=1
            return normal(e,o)
        e.ctr24[g]+=1
        s,r=de.observe(e,o,st.load(e.root24/'sense24.npz'))
        return s.sent(de.commit(e,n))
    Episode.act=run
    return Agent(src),kitchen,initial,encode,decode,step

def check(args):
    global mode
    src=R/'base' if args.src=='base' else R/'candidates'/args.src/'src'
    guard(2020)
    stamp=freeze(src)
    agent,kitchen,initial,encode,decode,step=boot(src)
    n=args.n
    for m in args.maps:
        spec=public()[m];k=kitchen(initial(spec,1))
        for name in args.names:
            for mode in args.groups:
                folder=D/'swap'/args.src/mode
                path=folder/f'{m}_{name}_{n}_{args.seed}.json'
                if path.is_file() and not args.replace:
                    assert read(path)['archive']==stamp
                    continue
                ref=D/'records'/'outside'/f'{m}_{name}.json'
                sd=read(ref)['seed'] if ref.exists()and not args.seed else args.seed or 12855022
                a=[];counts=Counter();tick=time.perf_counter()
                for i in (0,1):
                    seeds=[sd+10739*l+767*m for l in range(n)]
                    o=[initial(spec,seed)for seed in seeds]
                    for p in o[1::2]:p['players'].reverse()
                    agent.reset([s+i+1 for s in seeds],i)
                    partner=opponent(name,m,[s+2-i for s in seeds],i^1)
                    z=[encode(k,v)for v in o];sold=[0]*n
                    for t in range(400):
                        aa=agent.act_batch(o);bb=partner.act_batch(o)
                        for l,(u,v)in enumerate(zip(aa,bb)):
                            y,r=step(k,z[l],*((v,u)if i else(u,v)))
                            o[l]=decode(k,y,t+1);z[l]=y;sold[l]+=r
                    a.append(sold)
                    for h in agent.sessions:counts.update(getattr(h,'ctr24',{}))
                ref0=read(ref)['orders'] if ref.is_file()else None
                save(path,dict(archive=stamp,mode=mode,m=m,name=name,seed=sd,orders=a,counts=dict(counts),base=ref0,seconds=time.perf_counter()-tick,script=sha(__file__)))
                print(m,name,mode,int(np.sum(a)),dict(counts),round(time.perf_counter()-tick,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src');p.add_argument('maps',type=int,nargs='+')
    p.add_argument('--groups',nargs='+',default=['weak','tight','lock','persist'])
    p.add_argument('--names',nargs='+',default=['balanced','delivery','patient'])
    p.add_argument('--seed',type=int,default=0);p.add_argument('--n',type=int,default=8)
    p.add_argument('--replace',action='store_true')
    check(p.parse_args())

