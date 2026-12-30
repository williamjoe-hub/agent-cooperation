from pathlib import Path
P=Path(__file__).parent
def read(f):return (P/f).read_text('utf8')
def write(f,x):(P/f).write_text(x,'utf8')
def change(x,a,b,num=1):
    assert x.count(a)==num,(a,x.count(a))
    return x.replace(a,b)
x=read('wakegpu30.py')
x=change(x,"'wakeroll30.cu','wakegrad30.cu'","'odyssey30.h','odysseyroll30.cu','odysseygrad30.cu'")
x=change(x,"'learn_gather','learn_activate'","'odyssey_project','learn_gather','learn_activate'")
x=change(x,"        return left\n","        self.odyssey_project(n,left,n,block=128)\n        return left\n")
x=x.replace('(96,192),(192,)]','(96,256),(256,)]').replace('(96,192)))','(96,256)))').replace('192,96,192)','192,96,256)').replace('empty((n,192)','empty((n,256)')
x=change(x,'        if copies>1:', '''        if copies>1 and not span:
            # Different actions at each state, identical partner innovations.
            # Independent own noise is necessary for a valid leave-one-out return.
            group=noise.reshape(400,n//copies,copies,2)
            group[:,:,:,1]=group[:,:,:1,1].copy()
        elif copies>1:''')
write('odysseygpu30.py',x)
x=change(read('wakeroll30.cu'),'constexpr int NC=192;','constexpr int NC=256;')
write('odysseyroll30.cu',x)
x=change(read('wakegrad30.cu'),'id*192','id*256',2)
x=change(x,'    for(int j=0;j<jun::Q;j++){','''    // Stop-gradient on the forecast itself to keep probabilities calibrated.
    float gating[4];odyssey::gate(gating,y);
    for(int q=0;q<4;q++)for(int j=0;j<16;j++)d[192+16*q+j]=gating[q]*d[j];
    for(int j=0;j<jun::Q;j++){''')
x+='''
extern "C" __global__ void odyssey_project(float*y,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)odyssey::apply(y+i*256);
}
'''
write('odysseygrad30.cu',x)
x=read('wakehost30.cpp').replace('#include "wake30.h"','#include "wake30.h"\n#include "odyssey30.h"')
x=change(x,'C[96][192],c[192]','C[96][256],c[256]')
x=change(x,'u[96],y[192]','u[96],y[256]')
x=change(x,'k<192;k++)y[k]+=s*C[j][k];}','k<256;k++)y[k]+=s*C[j][k];}\n        odyssey::apply(y);')
write('odysseyhost30.cpp',x)
x=read('waketrain30.py').replace('from wakegpu30 import','from odysseygpu30 import')
x=change(x,"        if len(w['A'])==1408:return model_read(path)\n        assert len(w['A']) in (896,1088)","        if w['C'].shape[1]==256:return model_read(path)\n        assert len(w['A']) in (896,1088,1408)")
x=change(x,"elif k=='C':p[k][:,:144]=0.","elif k=='C':p[k][:,:w[k].shape[1]]=0.;p[k][:,192:]=0.")
x=change(x,'    val=np.zeros((t,n),','    val=np.zeros((t,n),')
x=change(x,'    nxt=np.full(n,12,','''    if copies>1 and not span:
        # Control variate. Sibling trajectories share map, role, peer, and
        # exogenous noise. Subtract the peers' TD residual at this time, NOT
        # the raw score before the choice was made.
        mask=out[:,:,0]>=0
        rr=np.zeros((n,),'f'); vv=np.zeros_like(rr)
        for k in range(t-1,-1,-1):
            rr=np.where(mask[k],y[k,:,3],discount*rr)
            view=rr.reshape(-1,copies)
            control=((view.sum(1,keepdims=True)-view)/(copies-1)).ravel()
            y[k,:,3]-=np.clip(control,-1.3,1.3)*.61
    nxt=np.full(n,12,''')
x=change(x,"'waketrain30.py','wakegpu30.py','wakeroll30.cu','wakegrad30.cu','wake30.h','makewake30.py'","'odysseytrain30.py','odysseygpu30.py','odysseyroll30.cu','odysseygrad30.cu','odyssey30.h','wake30.h','makeodyssey30.py'")
x=change(x,'copies=cfg.copies if paired else 1','copies=cfg.copies if paired else (cfg.twins if rng.random()<cfg.shared else 1)')
x=change(x,'and 400%cfg.span==0','and 400%cfg.span==0 and cfg.n%cfg.twins==0')
x=change(x,'strength=.4,check=3','strength=.4,check=3,twins=3,shared=.66')
write('odysseytrain30.py',x)
x=read('wakescore30.py').replace('wakehost30.dll','odysseyhost30.dll').replace('wakegpu30','odysseygpu30')
write('odysseyscore30.py',x)
x=read('wake30.py')
start=x.index('def apply_trip')
s=read('strait30.py').split('    def macro(')[1].split('def apply_trip')[0]
s=change(s,'            logits=h+y[:16]+.22*(r@y[32:96])','''            y[:16]+=forecast(y)@y[192:].reshape(4,16)
            logits=h+y[:16]+.22*(r@y[32:96])''')
x='''"""Conditional task scores based only on the current episode."""
from wake30 import Pilot as Observer,gap,paths,weights,encode
import numpy as np

_M=np.array([[-1,1,-1,-1,1,1,1,-1,1,1,0,0,0],
             [0,0,1,-1,1,-1,0,0,0,0,0,0,0],
             [0,0,0,0,0,0,0,1,1,1,1,1,-.26],
             [-.33,-.33,0,0,0,0,-.33,0,0,0,.4,.4,1]],'f')
def forecast(y):
    a=y[144:157];b=y[164:177]
    p=np.exp(.90*(a-a.max()));q=np.exp(.90*(b-b.max()))
    return _M@(p*(.725/p.sum())+q*(.415/q.sum()))

class Pilot(Observer):
    def macro('''+s+'\n'+x[start:]
write('odyssey30.py',x)

