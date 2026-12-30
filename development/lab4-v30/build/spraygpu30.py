"""Paired all-actions policy gradients with common random numbers and bootstrapped continuation.
Ordinary inverse temperature sampling follows each action. Only training uses the forks.
"""
from helmtrain30 import *
import helmgpu30 as actor
import helmtrain30 as trainlib

base=actor.kernel
def make():
    code=base()
    def replace(x,y):
        nonlocal code
        assert code.count(x)==1,x
        code=code.replace(x,y)
    replace('struct Lane{Scene z;int dest[16];};','struct Lane{Scene z;int dest[16];int lane,root;};')
    replace('encode(g,cur.z,features+i*FEAT,prior+i*PR,cur.dest);',r"""
    cur.lane=span>0?i%copies:0;
    cur.root=span>0 && step%span==0;
    encode(g,cur.z,features+i*FEAT,prior+i*PR,cur.dest);""")
    # All copies use the same random variates in their tail. Rotate the sampled
    # action at the first step so that lane 0 remains a true on-policy game.
    replace('float u=uniforms[2*i]*total;', 'float u=uniforms[2*(i-cur.lane)]*total;')
    replace('prob=l[best]/total;',r"""
            if(cur.root)best=(best+cur.lane)%6;
            prob=l[best]/total;""")
    # Only root entries receive action outcome supervision in columns 37:43.
    replace('float de=y[22]-z[4];',r"""
    if(z[7]<0.f){
        int code=37+sel;
        float e=y[code]-z[2];
        d[code]=.48f*fminf(1.f,fmaxf(-1.f,e))/n;
    }
    float de=y[22]-z[4];""")
    return code
actor.kernel=make

def paired(out,teacher,span,copies,lam,discount,rng,weight):
    if teacher or not span:
        return targets(out,teacher,span,copies,lam,discount,rng,weight)
    assert copies==6
    t,n,d=out.shape
    assert t%span==n%copies==0
    # Windows contain one on-policy prefix followed by six forced alternatives.
    # Avoid using the next window's value for a state that was reset at the boundary.
    blocks=t//span;k=n//copies
    src=out.reshape(blocks,span,n,d).transpose(1,0,2,3)
    root=src[0].reshape(blocks,k,copies,d)
    ids=root[:,:,:,0];valid=ids>=0
    assert np.all(valid[:,:,0])
    pr=np.where(valid,root[:,:,:,1],0)
    assert np.isfinite(pr).all() and np.max(abs(pr.sum(2)-1))<.001
    # Advantage sign comes from return differences, not the critic estimate at the fork.
    rewards=src[:,:,:,3]
    val=src[:,:,:,2]*4
    R=np.empty_like(rewards)
    quad=np.zeros((blocks,n),'f')
    ref=np.zeros_like(quad);task=np.full((blocks,n),7,'f');delay=np.full((blocks,n),100,'i')
    y=np.zeros((span,blocks,n,8),'f')
    y[:,:,:,:2]=src[:,:,:,:2]
    y[:,:,:,2]=-1;y[:,:,:,6]=src[:,:,:,9]
    for j in range(span-1,-1,-1):
        ev=src[j,:,:,8]
        task=np.where(ev>=0,ev,task)
        delay=np.where(ev>=0,0,delay+1)
        y[j,:,:,5]=np.where(delay<=28,task,7)
        if j==span-1:
            # Last pre-reset observation has a value estimate, but no next observation.
            ref[:-1]=val[j,:-1];ref[-1]=rewards[j,-1];quad[:]=ref
        else:
            ref=rewards[j]+discount*ref
            quad=rewards[j]+discount*quad
        R[j]=ref
        ref=lam*ref+(1-lam)*val[j]
    y[:,:,:,4]=.25*R
    use=src[:,:,:,0]>=0
    use[-1,:-1]=False
    advantage=R-val
    tmp=advantage[use]
    y[:,:,:,3]=np.clip((advantage-tmp.mean())/max(.08,float(tmp.std())),-4.,4.)
    ret=quad.reshape(blocks,k,copies)
    d=ret-(pr*ret).sum(2,keepdims=True)
    delta=np.clip(d,-1.25,1.25)
    # Advantage for forced action a is scaled by pi(a) / uniform(a). Keep
    # the row probabilities for a clipped importance update in the next epochs.
    w=delta*pr*6.
    norm=max(.055,float(np.sqrt((w*w).mean())))
    y[0,:,:,3]=np.clip((weight*span**.5/norm)*w,-12.,12.).reshape(blocks,n)
    y[0,:,:,2]=np.clip(delta*3.0,-1,1).reshape(blocks,n)
    y[0,:,:,7]=-1
    use[0]&=pr.reshape(blocks,n)>1.e-7
    idx=np.flatnonzero(use.transpose(1,0,2)).astype('i')
    return idx,np.ascontiguousarray(y.transpose(1,0,2,3).reshape(-1,8)[idx])
trainlib.targets=paired

