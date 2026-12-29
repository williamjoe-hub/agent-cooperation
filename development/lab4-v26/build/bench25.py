"""Local development only. Matched random streams for all candidate policies."""
from lab25 import *
from dynamics import initial,decode,step,encode
from core import kitchen
from policy_lib import greedy,feature_tensor
import argparse
RULES=('balanced','delivery','patient')
def deck(g,m):
    d={
      'core':list(RULES),
      'past':['live64-96'],
      'meals':['pg24_'+str(i)for i in range(11,23)],
      'crew':['live44-96','live45-192','live46-192','live47-160','live44-0','live45-0','live46-0','live47-0'],
      'evolve':['live0-128','live1-160','live2-128','live3-96','live4-128','live5-160','live6-192','live64-96'],
      'long':['live40-96','live41-96','live42-128','live43-128','live32-96','live33-96','live34-96','live35-96','live38-128','live39-128'],
      'cold':['wide-3-200','scratch-1-96','wide-4-104','scratch-2-64','supply-1-168','serve-1-168'],
      'style':['live0-32','live0-128','live1-64','live1-160','live2-128'],
      'old':['pg24_11','pg24_13','pg24_15','pg24_19'],
      'new':['wide-3-200','wide-4-200','scratch-0-96','serve-0-168','supply-0-168'],
      'panel':['live0-128','live1-160','pg24_13','pg24_11','wide-3-200','scratch-1-96','wide-4-104'],
      'odd':['live2-64','live2-128','pg24_17','pg24_21','scratch-2-64','supply-1-168','serve-1-168'],
      'stress':['live3-96','live4-128','live5-160','live6-192'],
      'novice':['live0-0','live1-0','live2-0','live0-64','live1-32'],
      'full':['live0-128','live1-160','live2-128','live3-96','live4-128','live5-160','live6-192','pg24_11','pg24_15','pg24_19','scratch-0-96','wide-3-200','serve-0-168','supply-0-168']}
    if g in d:return d[g]
    return g.split(',')
def file(m,name):
    if name.startswith('pg24_'):return V/'validation'/('trial'+name[5:])/f'rl{m}.npz'
    if name.startswith('live'):
        v,e=name[4:].split('-')
        return D/'partners'/f'peer_{m}_{v}'/f'net{e}.npz'
    if name in RULES:return SH/'policy_lib.py'
    typ,v,h=name.split('-')
    return V/'active'/typ/f'peer_{m}_{v}'/f'net{h}.npz'
class Local:
    def __init__(self,n,m,seeds,i):
        self.names=n;self.i=i;self.rng=[np.random.default_rng(k)for k in seeds]
        self.src=file(m,n)
        self.kind='rule'if n in RULES else 'pg'if n.startswith('pg')else'raw'
        if self.kind=='rule':return
        with np.load(self.src,allow_pickle=False)as w:
            if self.kind=='pg':
                self.p=tuple(w[k]for k in ('actor_0.kernel','actor_0.bias','actor_1.kernel','actor_1.bias','policy.kernel','policy.bias'))
            else:
                self.p=tuple(w[k]for k in 'AaBbCc')
                self.idx=w['idx'];self.scale=w['scale']
    def act_batch(self,obs):
        if self.kind=='rule':return [greedy(o,self.i,g,self.names)for o,g in zip(obs,self.rng)]
        A,a,B,b,C,c=self.p
        x=np.stack([feature_tensor(o,self.i).ravel()for o in obs]).astype('f')
        if self.kind=='raw':x=x[:,self.idx]*self.scale
        y=(np.tanh(np.tanh(x@A+a)@B+b)@C+c)[:,:6]
        p=np.exp(y-y.max(axis=1,keepdims=True)).astype(float)
        p/=p.sum(1,keepdims=True)
        return [int(g.choice(6,p=r))for r,g in zip(p,self.rng)]
def init_src(tag):
    if tag=='base' or tag.startswith('test-'):
        return B
    return R/'variants'/tag/'src'
def run_one(agent,peer,m,name,n,seed,trace=True):
    spec=public()[m]
    k=kitchen(initial(spec,seed))
    starts=[seed+7411*j+791*m for j in range(n)]
    times=[];orders=[];indicators=[];stats=[]
    if trace:hist=np.zeros((2,n,400,24),np.int16)
    for i in (0,1):
        side=i^1
        obs=[initial(spec,s)for s in starts]
        for o in obs[1::2]:o['players'].reverse()
        agent.reset([s+1+i for s in starts],i)
        he=peer(name,m,[s+2-i for s in starts],side)
        z=[encode(k,o)for o in obs]
        counts=np.zeros(n,int);wall=0.;peak=0.
        for t in range(400):
            tic=time.perf_counter()
            ours=agent.act_batch(obs)
            duration=time.perf_counter()-tic;peak=max(peak,duration);wall+=duration
            others=he.act_batch(obs)
            for j,(s,u,v) in enumerate(zip(z,ours,others)):
                assert 0<=u<=5 and 0<=v<=5
                y,r=step(k,s,*((v,u)if i else(u,v)))
                if trace:
                    e=agent.sessions[j]
                    row=hist[i,j,t]
                    row[:12]=(s[i],s[side],s[i+2],s[3-i],s[4][0],s[4][1]if len(s[4])>1 else 23,u,v,y[i+2],y[3-i],r,len(s[5]))
                    row[12:16]=(k.moves[s[i]][u]//4!=y[i]//4,k.moves[s[side]][v]//4!=y[side]//4,s[i]//4==y[i]//4,s[side]//4==y[side]//4)
                    row[16:20]=(s[i]//4+(-k.w,k.w,1,-1)[s[i]%4],s[side]//4+(-k.w,k.w,1,-1)[s[side]%4],e.active,getattr(e,'mode26',getattr(e,'mode25',-1)))
                    for l,(c,h)in enumerate(s[5][:4]):row[20+l]=c+(h==5)*82+(h==9)*164
                counts[j]+=r
                z[j]=y;obs[j]=decode(k,y,t+1)
        times.append([peak,wall])
        orders.append(counts.tolist())
        indicators.append([[getattr(e,'hits26',0),getattr(e,'hits25',0)]for e in agent.sessions])
        stats.extend([dict(mode=getattr(e,'mode26',0),model=getattr(getattr(e,'score25',None),'policy',''),first=getattr(getattr(e,'score25',None),'first',-1),aux=getattr(e,'debug26',{}))for e in agent.sessions])
    return dict(m=m,name=name,orders=orders,times=times,seeds=starts,n=n,hits=indicators,debug=stats),hist if trace else None
def main(args):
    guard(args.guard)
    src=init_src(args.tag);sys.path.insert(0,str(src))
    if args.tag.startswith('test-'):
        from patches26 import install
        install(args.tag[5:])
    from submission import Agent
    assert Path(sys.modules['submission'].__file__).parent==src
    ref=archive(src)
    agent=Agent(src)
    for m in args.maps:
        folder=R/'studies'/args.name/args.tag
        folder.mkdir(parents=True,exist_ok=True)
        rows=[]
        for group in args.groups:
            for n in deck(group,m):
                tgt=folder/f'{m}-{n}.json'
                if not file(m,n).exists():
                    if args.skip:continue
                    raise FileNotFoundError(file(m,n))
                params=dict(agent=ref,peer=sha(file(m,n)),geometry=public()[m]['map_hash'],seed=args.seed,n=args.n,script=sha(__file__))
                if tgt.exists():
                    r=read(tgt)
                    assert r['cfg']==params,tgt
                else:
                    guard(args.guard-680)
                    tic=time.perf_counter()
                    r,hist=run_one(agent,Local,m,n,args.n,args.seed,not args.light)
                    if hist is not None:np.savez_compressed(tgt.with_suffix('.npz'),tr=hist)
                    r.update(cfg=params,elapsed=round(time.perf_counter()-tic,3))
                    save(tgt,r)
                rows.append(r)
                print(args.tag,m,n,'mean',round(np.mean(r['orders']),3),'total',np.sum(r['orders']),'zero',(np.array(r['orders'])==0).sum(),'hits',np.sum(r['hits'],axis=(0,1)).tolist(),'wall',r['elapsed'],flush=True)
        print('complete',args.tag,m,len(rows),round(np.mean([r['orders']for r in rows]),4)if rows else None,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('tag');p.add_argument('maps',type=int,nargs='+')
    p.add_argument('--groups',nargs='+',default=['core'])
    p.add_argument('--n',type=int,default=8);p.add_argument('--seed',type=int,default=18506230)
    p.add_argument('--guard',type=int,default=3100);p.add_argument('--skip',action='store_true')
    p.add_argument('--light',action='store_true')
    main(p.parse_args())
