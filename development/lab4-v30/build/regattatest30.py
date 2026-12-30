"""Numerically check a batch of task and traffic preference updates against its fixed labels."""
from regattagpu30 import *
import regatta30 as pref
import argparse
def measure(y,u,h):
    # Standard actor's per-task scores and its conditional movement scores.
    n=len(y);indices=np.arange(n)
    a=u[:,0].astype('i');b=u[:,1].astype('i')
    same=a%16==b%16
    q=h[:,16:1040].reshape(n,16,64)
    logits=h[:,:16]+y[:,:16]+.22*(q@y[:,32:96,None])[:,:,0]
    d=logits[indices,a%16]-logits[indices,b%16]
    m=h[:,1040:1200].reshape(n,5,32)
    turns=h[:,1200:1296].reshape(n,-1,6)[indices,a%16].copy()
    turns[:,:5]+=y[:,96:101]+.29*(m@y[:,102:134,None])[:,:,0]
    delta=turns[indices,a//16]-turns[indices,b//16]
    d=np.where(same,delta,d)
    assert np.max(np.abs(d))<47.
    loss=np.minimum(0,np.sign(u[:,3])*(d-u[:,3]))
    return [float(np.mean(np.where(loss[ix]>-1.4,.5*loss[ix]**2,1.4*(-loss[ix]-.7))*u[ix,6]))
            for ix in (indices,same,~same)]
def run(q):
    budget(q.guard)
    rng=np.random.default_rng(87967280)
    n=144
    k,b,g=layout(public()[q.board]);trial=Trainer(n,4096,model_read(HOME/'nets'/q.name/f'net{q.step}.npz'),False)
    pref.warm(trial)
    trial.geo.set(mix.local(k,g))
    init=seats(k)
    batch=config(n,init,['fixed'],rng,6)
    batch[:,3]=np.repeat(rng.integers(8,38,n//6),6)
    data,trace,draws=trial.rollout(batch,9362014,2,debug=True,span=25,copies=6)
    assert np.all(draws[:,::6,None,1]==draws[:,:,1].reshape(400,n//6,6))
    assert np.all(trace[::25,::6,None,:6]==trace[::25,:,:6].reshape(16,n//6,6,6))
    idx,v,stats=pref.ranked(data,25,6,.996,.80)
    assert stats[2]>0 and stats[1]>0
    hints=trial.hints.get(np.empty((400*n,1312),'f'))[idx]
    def check():
        size=len(idx)
        trial.ind.set(idx)
        x=trial.act[0];trial.learn_gather(size*1088,trial.ind,trial.feed,x,size,block=256)
        y=trial.forward(x,trial.current,size,False).get(np.empty((size,144),'f'))
        return measure(y,v,hints)
    start=check()
    for j in range(9):trial.learn(idx,v,.000206,eta=1.,ent=0.,aux=0.,coeff=0.)
    end=check()
    trial.close()
    print('cases',stats,'loss',start,'now',end,flush=True)
    assert end[0]<start[0] and np.isfinite(end).all()
if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('board',type=int);arg.add_argument('name');arg.add_argument('step',type=int)
    arg.add_argument('--guard',type=int,default=2850)
    run(arg.parse_args())

