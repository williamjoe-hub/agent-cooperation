"""Joint prediction auxiliary heads for option PPO. Never use future events or partner classes in inference."""
import numpy as np

def next_events(y,first,counts):
    # Exact shared time even when options end at different ticks.
    start=(y[:,1]+512*y[:,2]).astype(np.int32)
    finish=start+y[:,4].astype(np.int32)
    event=np.zeros((len(y)+1,10),'f')
    event[1:,:8]=y[:,5:13]
    event[1:,8]=y[:,14]
    event[1:,9]=y[:,15]
    np.cumsum(event,axis=0,out=event)
    return np.concatenate([np.clip(event[np.searchsorted(finish,start+t,side='right')]-event[:-1],0.,1.)for t in (10,24,52)],axis=1)
def split_grad(b,aux,targets,weight):
    f,g=aux
    err=(1./(1.+np.exp(-np.clip(b@f+g,-20.,20.)))-targets)*(weight/(len(b)*len(g)))
    return err@f.T,(b.T@err,err.sum(0))
def surprise(adv,y,init,cnt):
    # Keep atypically long jams from monopolizing the policy-update variance.
    scale=np.sqrt(np.add.reduceat(adv**2,init)/cnt+.0064)
    sigma=np.maximum(.10,.62*adv.std()+.38*scale[y[:,2].astype('i')])
    r=(adv-adv.mean())/sigma
    return (4.*np.tanh(.25*r)).astype('f')
