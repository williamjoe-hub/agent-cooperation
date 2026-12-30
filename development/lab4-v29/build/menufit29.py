"""On-policy residual task ranking with a score function shared by every available task."""
from menubase29 import *
from assist29 import grad
import argparse
def run(cfg):
    budget(cfg.guard)
    start=time.perf_counter();m=cfg.seed%113;n=cfg.n;assert n%4==0
    where=BUILD/'nets'/cfg.name;where.mkdir(exist_ok=True,parents=True)
    assert not (where/'current.json').exists()
    rng=np.random.default_rng(cfg.seed);env=own(cfg)
    initial=AC/(cfg.load+'.npz')
    anchor=original(cfg.load);p=policy(cfg,rng);d=896
    files=[initial,AC/'lantern28.npz',BUILD/'menu29.hpp',BUILD/'menu29.inc',BUILD/'menubase29.py',BUILD/'geocore29.hpp',BUILD/'catalog29.py',
        BUILD/'council29.hpp',BUILD/'menu29.dll',BUILD/'layouts.json',D26/'coach'/'gym24.cpp',Path(__file__)]
    if cfg.fine:files.append(BUILD/'nets'/cfg.fine.rstrip('0123456789')/('net'+cfg.fine[len(cfg.fine.rstrip('0123456789')):]+'.npz'))
    info=dict(config=vars(cfg),peers=env.fact,code=memo(files),teacher=sha(initial))
    dll=env.dll
    xbuf=np.empty((400*n,d),'f');hbuf=np.empty((400*n,22),'f')
    rbuf=np.empty((400*n,18),'f');lens=np.zeros(n,'i')
    fbuf=np.empty((400*n,22,144),'f')
    q=[v.copy()for v in anchor]
    q[0]=np.pad(q[0],((0,6),(0,0)));q[4]=q[4][:,-1:].copy();q[5]=q[5][-1:].copy()
    weights=p+q
    mu=[np.zeros_like(v)for v in weights];sigma=[np.zeros_like(v)for v in weights]
    slow=[v.copy()for v in p];tick=0;history=[];sample=[];checkpoints={}
    def collect(step,validate=False):
        g=np.random.default_rng(381319+m*7919) if validate else rng
        zone,starts,view=env.sample(step,validate)
        pairs=starts[g.integers(len(starts),size=n)]
        peer=g.integers(4,size=n,dtype='i')
        temp=g.uniform(cfg.low,cfg.high,size=n).astype('f')
        fixed=int(not validate and step%cfg.pair==0)
        if validate:peer=np.asarray(np.linspace(0,3,n),'i');temp[:]=1.
        else:
            for v in [pairs,peer,temp]:
                v[2::4]=v[::4];v[3::4]=v[1::4]
        raw=tr.joined(slow if validate else p)
        frozen=remix(anchor,view)
        size=dll.trainShared29(int(g.integers(1,1<<30)),n,int(validate),
                  *(a.ctypes.data for a in (pairs,peer,temp,raw,frozen,xbuf,hbuf,fbuf,rbuf,lens)),fixed)
        assert 0<size<=400*n and size==lens.sum()
        z=rbuf[:size];x=xbuf[:size];h=hbuf[:size];f=fbuf[:size]
        first=np.cumsum(lens)-lens;assert np.all(np.add.reduceat(z[:,4],first)==400)
        total=np.add.reduceat(z[:,5:],first)
        orders=total[:,3]+total[:,7]
        row=dict(map=zone,step=step,n=size,mean=round(float(orders.mean()),4),orders=orders.astype(int).tolist(),team=peer.tolist(),events=total.sum(0).astype(int).tolist(),
            changes=int((h.argmax(1)!=z[:,0]).sum()),new=int((z[:,0]>=18).sum()),fixed=fixed,steps=400*n)
        if validate:sample.append(row);return
        env.update(zone,orders,fixed);history.append(row)
        guide=np.zeros((n,6),'f');guide[np.arange(n),peer]=3.2
        guide[:,-2]=(temp-1.)*4.;guide[:,-1]=np.arange(n)%2
        return x,h,z,first,guide,f
    def learn(step):
        nonlocal tick
        x,h,z,first,guide,f=collect(step)
        ratio=step/cfg.steps
        row=z[:,2].astype('i');action=z[:,0].astype('i')
        active=z[:,3];startstep=z[:,1].astype('i');timecost=z[:,4]
        ctx=np.concatenate([x,guide[row]],axis=1)
        prior=probs(h)
        before=apply(x,h,f,p)[0][np.arange(len(x)),action]
        ca,cb,cc,cd,ce,cf=q
        v=(np.tanh(np.tanh(ctx@ca+cb)@cc+cd)@ce+cf).ravel()
        assert before.min()>0 and np.isfinite(v).all()
        scale=cfg.shaping*max(.15,1.-ratio)
        reward=z[:,5:]@np.array([.119*scale,.037*scale,.155*scale,1.0]*2+[-.0015,-.0028,-.0008,-.0009,-.0011],'f')
        reward-=cfg.cost*timecost
        gamma=cfg.gamma**timecost
        delta=reward+gamma*np.roll(v,-1)-v
        end=first+lens-1;delta[end]=(reward-v)[end]
        decay=gamma*cfg.lam**(timecost**.74)
        adv=np.empty(len(x),'f');buf=np.zeros(n,'f')
        for j in range(int(lens.max())-1,-1,-1):
            valid=lens>j;pos=first[valid]+j
            adv[pos]=buf[valid]=delta[pos]+decay[pos]*buf[valid]
        returns=v+adv
        board=np.zeros((n,401),'f');board[row,(startstep+timecost).astype('i')]=reward+cfg.cost*timecost
        board=np.cumsum(board,axis=1)
        def paired(dt):
            e=np.minimum(400,startstep+dt)
            return board[row,e]-board[row^2,e]
        lead=np.clip(.64*paired(400)+.24*paired(154)+.12*paired(81),-2.4,2.4)
        def norm(v):
            sub=v[active>0];return (v-sub.mean())/max(.075,sub.std())
        scores=norm(norm(adv)*(1.-cfg.rel)+cfg.rel*norm(lead))*active
        lr=cfg.lr*(1.-.81*ratio)
        for _ in range(cfg.epochs):
            shuffle=rng.permutation(len(x))
            for base in range(0,len(x),cfg.mb):
                ids=shuffle[base:base+cfg.mb]
                if len(ids)<cfg.mb//6:continue
                obs=x[ids];prob,z0=apply(obs,h[ids],f[ids],p)
                valid=np.arange(len(ids)),action[ids]
                r=prob[valid]/np.maximum(before[ids],1.e-8)
                val=scores[ids]*r
                val[((val>0)&(r>1.16))|((val<0)&(r<.84))]=0.
                log=np.log(np.maximum(prob,1.e-10));ent=(prob*log).sum(1,keepdims=True)
                adjust=cfg.ent*(1.-.75*ratio)*prob*(log-ent)
                adjust+=cfg.clone*(1.-.6*ratio)*(prob-prior[ids])
                adjust*=active[ids,None]
                prob[valid]-=1
                dz=(prob*val[:,None]+adjust)/len(ids)
                u=ctx[ids];f0=np.tanh(u@ca+cb);f1=np.tanh(f0@cc+cd)
                dv=.31*np.clip(f1@ce+cf-returns[ids,None],-1.4,1.4)/len(ids)
                gs=gradient(p,obs,z0,dz)+grad(q,u,f0,f1,dv)
                size=math.sqrt(sum(float(np.sum(j*j))for j in gs))
                tick+=1;rate=lr*math.sqrt(1-.999**tick)/(1-.9**tick)
                for j,dv in enumerate(gs):
                    if size>.70:dv*=.70/size
                    mu[j]*=.9;mu[j]+=.1*dv;sigma[j]*=.999;sigma[j]+=.001*dv*dv
                    diff=rate*mu[j]/(np.sqrt(sigma[j])+1.e-6)
                    weights[j]-=diff*(.62 if j==0 else .77 if j>=8 else 1.)
        rho=min(.968,1.-1/(step+1))
        for w,t in zip(slow,p):
            w*=rho;w+=t*(1.-rho)
    for step in range(cfg.steps+1):
        if step:
            if step%16==0:budget(2490)
            learn(step)
        if step%cfg.save==0 or step==cfg.steps:
            collect(step,True)
            file=where/f'net{step}.npz'
            np.savez_compressed(file,**dict(zip('AaBbCcDd',slow)))
            checkpoints[step]=sha(file)
            elapsed=round(time.perf_counter()-start,2)
            desc=dict(**info,history=history,validation=sample,checkpoints=checkpoints,seconds=elapsed,env_steps=step*400*n)
            save(where/'current.json',desc)
            print(cfg.name,step,'train',round(np.mean([h['mean']for h in history[-100:]]),4)if history else 0,
                'check',sample[-1]['mean'],'changes',sample[-1]['changes'],'new',sample[-1]['new'],'seconds',elapsed,flush=True)
    save(where/'done.json',desc)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name');ap.add_argument('--load',default='lighthouse/net1920');ap.add_argument('--fine')
    for k,d in dict(steps=6000,n=16,save=400,low=.79,high=1.22,lr=.00186,seed=3568412,mb=950,group='doors',
        maps=160,begin=160,interval=680,view=1,extra=.27,rel=.21,ent=.013,clone=.022,shaping=.52,lam=.966,
        gamma=.996,cost=.002,epochs=2,pair=3,guard=3170).items():ap.add_argument('--'+k,type=type(d),default=d)
    run(ap.parse_args())

