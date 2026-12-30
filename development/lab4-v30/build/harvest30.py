"""Compact guidance for an observed kitchen, only while the partner is predictable."""
from dynamics import encode
from functools import lru_cache
from track25 import Track
from rescue27 import send
import numpy as np
from pathlib import Path
def stamp(z,i,model):
    si,qi,nv,nt,pots,boxes,layer,store=model
    code=0
    for n,h in z[5]:
        if h!=3 or n not in boxes:return -1
        code|=1<<boxes.index(n)
    for idx in pots[::-1]:
        v=z[4][idx]
        code=code*23+(v-(v>20))
    u=si[z[i]]*nv+qi[z[i^1]]
    u=u*4+min(3,z[i+2]>>1)
    u=u*4+min(3,z[3-i]>>1)
    return u*nt+code
def answer(z,i,n,model):
    u=stamp(z,i,model)
    if u<0:return
    tab=model[-1];key=u+model[-2][n]
    if isinstance(tab,tuple):
        keys,entry=tab
        j=keys.searchsorted(np.uint32(key))
        if j<len(keys)and int(keys[j])==key:return int(entry[j])&7
    else:return int(tab[key])&7
@lru_cache(2)
def fetch(tag,m,scheme):
    file=Path(__file__).parent/('market30_'+tag+str(m)+'.npz')
    with np.load(file,allow_pickle=False)as z:
        return (z['si'].tolist(),z['qi'].tolist(),int(z['nv']),int(z['nt']),z['active'].tolist(),z['boxes'].tolist(),z['layers'].tolist(),
            (np.cumsum(z['keys'],dtype='u4'),z['act']))
def play(e,o,old,setting):
    if getattr(e,'farm_off',False):return old(e,o)
    tag,scheme,lo,flag,first,last=setting
    if not hasattr(e,'farm30'):e.farm30=Track()
    i=e.role;t=o['step'];m=e.surface24
    z=encode(e.k,o);w=e.farm30
    prev=w.last;w.observe(e.k,z,i,t)
    if t>=52 and w.other(12) and flag<10:e.farm_off=True
    a=w.last=int(old(e,o))
    if e.active or t<first or t>=last or w.pause>=5 or w.blocked>=4:return a
    if flag<10:
        if not w.strong(lo):return a
        if flag and max(w.ll)-w.ll[flag-1]>.01:return a
    else:
        if t<lo or w.strong(6)or not w.other(8):return a
        if flag==11 and not getattr(getattr(e,'forecast26',None),'promoted',False):return a
        if flag==12 and w.dry>32:return a
        if flag==13 and (w.dry>32 or w.still>12):return a
    who=w.ll.index(max(w.ll))
    model=fetch(tag.replace('~',str(who)),m,scheme)
    b=answer(z,i,400-t,model)
    if b is None or a==b or (b==prev and w.pause>=2):return a
    x=send(e,b)
    if hasattr(e,'forecast26'):
        c=e.forecast26;c.w.last=x
        for key in ('new','probe','actor'):
            if hasattr(c,key):getattr(c,key).pick=-1
    for key in ('turns27','pantry27','order29'):
        if hasattr(e,key):getattr(e,key).last=x
    if hasattr(e,'m25'):e.m25.last=x;e.m25.option=-1
    return w.sent(e,x,35)
