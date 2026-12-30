"""Score the same task observed on different layouts with shared, candidate-conditioned weights."""
from catalog29 import *
import catalog29
F=c.c_float
def library():
    dll=c.CDLL(str(BUILD/'menu29.dll'));I=c.c_int;U=c.c_void_p
    for name,args,ret in [('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),
            ('trainShared29',[I,I,I]+[U]*10+[I],I),('menuCheck29',[U,I,I,I]+[U]*6,I),
            ('sharedReplay',[I]+[U]*6+[F,F],I),('forms29',[I]+[U]*4,U)]:
        fn=getattr(dll,name);fn.argtypes=args;fn.restype=ret
    lantern(dll);return dll

def own(cfg):
    catalog29.engine=library
    return Catalog(cfg)

def policy(cfg,rng):
    if cfg.fine:
        with np.load(BUILD/'nets'/cfg.fine.rstrip('0123456789')/('net'+cfg.fine[len(cfg.fine.rstrip('0123456789')):]+'.npz'))as z:return [z[k]for k in 'AaBbCcDd']
    def layer(i,j,w):
        return [(rng.normal(size=(i,j))*(w/math.sqrt(i))).astype('f'),np.zeros(j,'f')]
    return layer(896,48,1.16)+layer(144,48,1.43)+layer(48,24,1.21)+layer(24,1,.097)

def probs(q):
    a=np.exp(q-q.max(1,keepdims=True));return a/a.sum(1,keepdims=True)
def apply(x,h,f,p):
    A,a,B,b,C,c,D,d=p
    g=np.tanh(x@A+a)
    index=np.nonzero(h>-40)
    choices=f[index]
    u=np.tanh(choices@B+b+g[index[0]])
    v=np.tanh(u@C+c)
    value=h.copy();value[index]+=(v@D+d).ravel()
    return probs(value),(index,choices,g,u,v)

def gradient(p,x,saved,dy):
    ids,f,g,u,v=saved
    dw=dy[ids][:,None]
    dv=(dw@p[6].T)*(1-v*v)
    du=(dv@p[4].T)*(1-u*u)
    dg=np.add.reduceat(du,np.flatnonzero(np.r_[True,np.diff(ids[0])!=0]),axis=0)
    assert len(dg)==len(g)
    dp=dg*(1-g*g)
    return [x.T@dp,dp.sum(0),f.T@du,du.sum(0),u.T@dv,dv.sum(0),v.T@dw,dw.sum(0)]

