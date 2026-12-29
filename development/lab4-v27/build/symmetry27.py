"""Average option preferences after relabeling equivalent views of the same kitchen."""
from functools import lru_cache
import numpy as np

def relabel(k,t,exchange):
    p=np.arange(640,dtype='i');mult=np.ones(640,'f');a=np.arange(18,dtype='i')
    # For every original field store its position in the transformed observation.
    width=k.w;height=max(k.floor)//width+2
    tri=t&4;rx=t&1;ry=t&2
    for base in [14,79]:
        for h in range(2):
            number=(height if h else width)-2
            off=base+7*h
            target=base+7*(int(not h) if tri else h)
            p[off:off+7]=np.arange(target,target+7)
            if rx and not h or ry and h:p[off:off+number]=p[off:off+number][::-1]
    def transform(u):
        d=((-1,0),(1,0),(0,1),(0,-1))
        y,x=d[u]
        if rx:x=-x
        if ry:y=-y
        return d.index((x,y)if tri else(y,x))
    for off,length in [(28,1),(93,1),(190,1),(316,4),(446,5),(617,4)]:
        for j in range(4):
            b=off+length*j;c=off+length*transform(j)
            p[b:b+length]=np.arange(c,c+length)
    for j in range(4):a[14+j]=14+transform(j)
    if tri:p[188],p[189]=189,188
    if rx:mult[188]=-1
    if ry:mult[189]=-1
    if exchange:
        a[3],a[4]=4,3
        structures=[(144,18),(226,10),(336,25),(422,12),(589,3),(604,3)]
        for off in (480,505,530,555):structures.extend(((off,3),(off+6,3)))
        for start,length in structures:
            p[start:start+length*2]=np.roll(p[start:start+length*2],length)
        mult[467:469]=-1.
    assert len(set(p.tolist()))==640 and len(set(a.tolist()))==18
    return np.argsort(p).astype('i'),mult[np.argsort(p)],a
@lru_cache(256)
def views(k,method):
    out=[]
    for t in range(8):
        sz=[(c%k.w,c//k.w)for c in k.pots]
        def orient(x,y):
            a=(-x if t&1 else x,-y if t&2 else y)
            return a if t&4 else a[::-1]
        ex=orient(*sz[0])>orient(*sz[1])
        if method==0 and t!=0:continue
        if method in (2,4) and t not in [0,3,5,6]:continue
        if method in (3,5) and t not in [0,3]:continue
        out.append(relabel(k,t,ex if method not in (4,5,6)else False))
        if method==7:out.append(relabel(k,t,not ex))
    return tuple(np.ascontiguousarray(z)for z in zip(*out))
def values(k,x,h,p,method):
    order,sign,pick=views(k,method)
    A,a,B,b,C,c=p
    xx=x[order]*sign
    v=np.tanh(np.tanh(xx@A+a)@B+b)@C+c
    return h+np.take_along_axis(v[:,:18],pick,axis=1).mean(0)

