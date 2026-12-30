"""Compressed optimal-response lookup for familiar partners on public layouts."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from track25 import Track
from rescue27 import send
from dynamics import encode
from rail25 import read

def file(name,m):
    return Path(__file__).parent/f'canal30_{name}_{m}.npz'

@lru_cache(48)
def orient(k):
    let={}
    for item in (1,3,5,9):
        active=set(k.counters)
        if item==1:
            active.update(k.onions)
            active.update(k.plates)
        elif item==9:active.update(k.goals)
        else:active.update(k.pots)
        base=let[item]={}
        for c in k.floor:
            front=-1
            for j,u in enumerate((-k.w,k.w,1,-1)):
                h=4*c+j
                if c+u not in active:
                    if front<0:front=h
                    base[h]=front
                else:base[h]=h
    return let

def code(k,z,i):
    if len(z[5])>3:return None
    x=0
    for p,h in reversed(z[5]):
        x=(x<<8)+p+(82 if h==5 else 164 if h==9 else 0)
    v=orient(k)[z[2+i]][z[i]]
    return int((x<<34)|(v<<25)|(z[1-i]<<16)|((z[i+2]>>1)<<13)|((z[3-i]>>1)<<10)|(z[4][0]<<5)|(z[4][1]if len(z[4])>1 else 23))

def fetch(k,z,i,path,horizon):
    x=code(k,z,i)
    if x is None:return None
    ks,a=read(path)
    if x<1<<50:
        h=x|((horizon+16)<<54)
        j=int(ks.searchsorted(np.uint64(h)))
        if j<len(ks) and int(ks[j])==h:return int(a[j])
    j=int(ks.searchsorted(np.uint64(x)))
    if j<len(ks) and int(ks[j])==x:return int(a[j])
    return None

def play(e,o,old,options):
    m=e.surface24
    if m not in options or getattr(e,'stopCanal30',False):return old(e,o)
    t=o['step'];k=e.k;i=e.role
    name,delay,side,restrict,mode=options[m]
    if restrict and restrict!=i+1:return old(e,o)
    z=encode(k,o)
    if side and (z[i]//4%k.w<k.w//2)!=(side==1):return old(e,o)
    if not hasattr(e,'canal30'):e.canal30=Track()
    w=e.canal30;prev=w.last
    w.observe(k,z,i,t)
    if t>=47 and w.other(12):e.stopCanal30=True
    move=w.last=int(old(e,o))
    if e.active or w.pause>5 or w.blocked>=4 or not w.strong(delay):return move
    if mode==1 and t>=56:return move
    if mode==2 and t<300:return move
    if mode==3 and min(w.bad)>.035*t+.33:return move
    if mode==4 and w.ll[1]<max(w.ll[0],w.ll[2]):return move
    if mode==5 and w.ll[1]>=max(w.ll[0],w.ll[2]):return move
    name=name.replace('@',str(i)).replace('~',str(w.ll.index(max(w.ll))))
    u=fetch(k,z,i,file(name,m),400-t)
    if u is None or move==u or (w.pause>2 and prev==u and u!=4):return move
    a=send(e,u)
    for key in ('turns27','pantry27','order29'):
        if hasattr(e,key):getattr(e,key).last=a
    if hasattr(e,'m25'):e.m25.last=a;e.m25.option=-1
    return w.sent(e,a,39)

