"""Integrate the job actor while preserving the ongoing match estimator."""
import option25 as policy
import beacon24,specialist24,decide24

def context(e,o,m):
    if not hasattr(e,'m25'):e.m25=policy.Memory()
    if not hasattr(e,'record24'):e.record24=specialist24.Record()
    w=e.record24
    w.observe(e,m)
    mem=e.m25;t=o['step'];s=e.sense24
    if getattr(mem,'stamp',-2)!=t-1:mem.option=-1;mem.prev=None
    mem.stamp=t;mem.observe(e.k,s.previous,e.role,t)
    return w,mem

def propose(e,m,w,mem,version):
    s=e.sense24;r=e.track24;t=r.t
    if t<10:return
    p=beacon24.score(e,s,r,w)
    likely=p[4]+p[5]
    err=min(s.loss)
    if version>=90:
        if t<12:return
        return {1:'cross500',4:'ring1250',6:'piers800',7:'cross1450'}[m]
    if err<=.084*t or p[0]>.6 or err<2:return
    weak=mem.since>=22 or w.since>=29 or w.frozen>=21
    raw=p[5]>.44 or p[5]>.26 and p[5]>p[4] and w.stat.features()[-1]>.07
    warm=p[4]>.48 or (p[4]>.23 and likely>.64 and not raw)
    if version in (1,3,5):
        if p[4]>.25 and weak and not raw:warm=True
        if p[5]>.23 and p[5]>p[4] and weak:raw=True
    if m==1:
        if raw and not warm:return 'cross500'
    elif m==6:
        if warm and not raw:return 'piers800' if version<2 else 'piers300'
    elif m==4:
        if warm:return 'ring1250' if version<2 else 'cross1450'
        if raw and version in (1,3,4):return 'cross1450'
    elif m==7 and warm and w.fed<.026*t and t>=34:
        return 'cross1450'

def invoke(e,o,m,prior,path,version=0):
    w,mem=context(e,o,m);t=mem.t
    z=e.sense24.previous;i=e.role;k=e.k
    key=propose(e,m,w,mem,version)
    if version<90:
        if mem.blocked>=4 or mem.since>=35 and mem.since%20==15:
            mem.cool=t+14
        if key:
            mem.tag=key
            mem.lease=t+12
        elif t<getattr(mem,'lease',0) and min(e.sense24.loss)>.10*e.track24.t:
            key=mem.tag
        if t<getattr(mem,'cool',0):key=None
    if not key:
        mem.option=-1
        u=prior()
    else:
        if getattr(mem,'chosen',None)!=key:mem.option=-1
        a=policy.choose(k,z,i,mem,policy.load(path,key))
        u=decide24.commit(e,a)
        e.hits24=getattr(e,'hits24',0)+1
    mem.chosen=key
    mem.last=u
    return u
