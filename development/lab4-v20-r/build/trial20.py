"""Select a stochastic best response from the current episode's visible transitions."""
import numpy as np
from belief20 import Belief
from dynamics import encode
from flow19 import lookup
def load(path):
    out={}
    with np.load(path,allow_pickle=False)as d:
        for key in d.files:
            if not key.startswith('board'):continue
            label=key[5:]
            books={}
            for group in (1,2,3):
                name=label+'_'+str(group)
                if 'keys'+name in d:books[group]=(d['keys'+name],d['moves'+name])
            out[tuple(map(tuple,d[key]))]=(int(label),d['weights'+label],books)
    return out
def select_group(m,r,g,mode):
    n=r.n
    if n<6:return
    err=r.error()
    strong=g==2 and r.score[2]-r.score[1]>.6
    if mode==31:
        if min(r.mistake)<2 or err<.10:return
        if m==1:
            if g==2 or err>.37:r.recover20=42
            if getattr(r,'recover20',0)>0:
                r.recover20-=1
                return 2
            return 3
        if m==7:
            if g==2 and err>.2:return 2
            if err>.22 and g==1:return 3
        if m==9:
            if strong or g==2 and n>30:return
            if err>.255 or r.sums[4]>=max(3,n*.063) or r.wait20>=25:
                r.mistrust=34
            if getattr(r,'mistrust',0)>0:
                r.mistrust-=1
                if r.accepted==0 or r.sums[4]>=n*.065 or err>.265:return 3
            if err>.12 or n>=45 and r.accepted>0:return 1
            return
    if m==1:
        if err<.15 or n<10:return
        if strong or (g==2 and n>=35):r.recover20=22
        if getattr(r,'recover20',0)>0:
            r.recover20-=1
            return 2
    elif m==7:
        if err<.15 or n<10:return
        if strong or g==2 and n>=23:return 2
    elif m in (4,5,6,9):
        if g==2 and (n>=18 or strong) or err>.44:return
        if err<(.115 if n>=27 else .14):return
        if m==6:
            if g==1 and n>=8:return 1
        if m==4:
            if g==1 and n>=10:return 1
        if m==9:
            # Abandon the counter route when the other cook walks past
            # ingredients or never reaches the pass-through side.
            if n>=36 and r.offers>=2 and r.accepted==0 and r.wait20>=23:
                r.failed=True
            if r.failed or n>=33 and (err>.295 or r.sums[4]>.09*n):
                if g==1:return 3
                return
            if n>=12 and (g==1 or err>=.17):return 1

def move(e,obs,old,config,mode=0):
    m,coef,books=config
    k,i=e.k,e.role
    if not hasattr(e,'match20'):
        r=e.match20=Belief()
        r.offers=r.accepted=r.wait20=0
        r.failed=False
    r=e.match20
    z=encode(k,obs)
    o=r.old
    r.update(k,z,i)
    if o is not None and m==9:
        if o[2+i]==3 and z[2+i]==1 and z[5]!=o[5]:r.offers+=1
        if o[3-i]==1 and z[3-i]==3 and z[5]!=o[5]:r.accepted+=1
        r.wait20=r.wait20+1 if z[5] else 0
    g=r.infer(coef)
    group=select_group(m,r,g,mode)
    if group in books and obs['step']<379 and r.repeat<4 and r.stall<6 and r.freeze<20:
        b=lookup(k,z,i,books[group],1 if group==1 else 2)
        if b is not None and not(r.repeat>=2 and r.last==b and b!=4):
            e.response.reset_motion()
            e.exchange.clear()
            r.decisions+=1
            return r.sent(b)
    return r.sent(old(e,obs))
