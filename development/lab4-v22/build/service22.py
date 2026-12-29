"""Select a stochastic response using only progress within this episode."""
from dynamics import encode
from flow19 import compass
from belief20 import Belief
from detect20 import evidence
from bypass22 import repair
import numpy as np
from functools import lru_cache
def state_key(k,z,i,kind):
    if len(z[5])>3:return
    co=compass(k);s=co[z[i]]
    q=co[z[1-i]] if kind==1 else z[1-i]
    packed=0
    for p,h in reversed(z[5]):
        if h==9 or p>127:return
        packed=(packed<<8)+p+128*(h==5)
    return (packed<<34)|(s<<25)|(q<<16)|((z[2+i]//2)<<13)|((z[3-i]//2)<<10)|(z[4][0]<<5)|z[4][1]
def lookup(book,key,h):
    if key is None or book is None:return
    keys,moves=book
    if 0<h<=94 and key<(1<<50):
        stamp=key|(h<<57)
        j=int(keys.searchsorted(np.uint64(stamp)))
        if j<len(keys) and int(keys[j])==stamp:return int(moves[j])
    j=int(keys.searchsorted(np.uint64(key)))
    if j<len(keys)and int(keys[j])==key:return int(moves[j])
@lru_cache(1)
def load(path):
    out={}
    with np.load(path,allow_pickle=False) as f:
        for name in f.files:
            if not name.startswith('map'):continue
            m=int(name[3:])
            book={}
            for col in f.files:
                if col.startswith(f'k{m}_'):
                    tag=col.split('_')[1]
                    book[tag]=(f[col],f['a'+col[1:]])
            book["evidence"]=((f[f"obs{m}"],f[f"chance{m}"]),f[f"coef{m}"])
            out[tuple(map(tuple,f[name]))]=(m,book)
    return out

def choose(e,obs,old,config,mode=1):
    if not hasattr(e,'forecast'):e.forecast=Belief()
    r=e.forecast
    i=e.role;k=e.k
    z=encode(k,obs)
    m,books=config
    predictor,coef=books["evidence"]
    evidence(r,k,r.old,z,i,predictor)
    r.update(k,z,i)
    r.infer(coef)
    def keep():
        return r.sent(old(e,obs))
    def send(u):
        e.response.reset_motion()
        e.exchange.clear()
        r.decisions+=1
        return r.sent(u)
    if mode in (11,12,13) or mode>=20 and m==9:
        if not hasattr(r,"walks"): r.walks={}
        cell=z[i]//4
        r.walks[cell]=r.n
        u=repair(r,k,z,i,mode-10 if mode<20 else 1)
        if u is not None and (mode<20 or r.locked>=14 and r.flat>20 and (mode<21 or r.pause18>=80 and z[1-i]//4 in (10,33) and r.n>100)):return send(u)
        if mode<20:return keep()
    if r.stall>=7 or r.repeat>=4 or r.freeze>=24:return keep()
    est=min(range(3),key=r.mistake.__getitem__)
    name='bring' if est==1 else 'cool'
    kind=0
    if mode>=14:
        n=r.n
        a,b,c=r.prob
        pg=c-max(a,b)
        direct=b-a
        err=r.error()
        if mode>=21:
            if n<14:return keep()
            if err>.112 and (r.clan==2 or pg>-.8):
                if m==1 and r.n>=25 and mode in (21,22):
                    if r.overdue>=18 or r.flat>=35 or r.pause18>=65:
                        r.unblock=45 if mode==21 else 160
                    if getattr(r,"unblock",0)>0:
                        r.unblock-=1
                        b=lookup(books.get('actor'),state_key(k,z,i,2),obs['remaining'])
                        if b is not None and not(r.repeat>=2 and b==r.last and b!=4):return send(b)
                return keep()
            if err>.112 and (n<24 or r.clan!=1 or pg>-3.2 or r.items<2 or err>.405):return keep()
        if n<8:return keep()
        if err<=.111 and r.clan!=2:
            pass
        elif min(r.mistake)<2 or err<.125:return keep()
        elif r.clan==2 or pg>=-.6:
            if m==1 and mode in (16,17,20) and (pg>.75 or r.clan==2 and pg>-1.2):
                name="actor";kind=2
            else:return keep()
        elif m==9:
            if direct>-.55 or n<12 or pg>-1.5:return keep()
            name="macro";kind=1
        elif m==1 or n>=15 and (r.clan==1 or pg < -4.5):
            if direct>.25:
                if mode in (14,20) and m not in (7,1):return keep()
                name="motion";kind=3
            else:name="macro";kind=1
        else:return keep()
    if mode==2:name='bring'
    if mode==3:name='cool'
    if mode==4 and (r.n<14 or r.error()>.112):return keep()
    if mode==5 and (r.n<10 or r.error()>.132 or obs['remaining']>94):return keep()
    if mode==6:name='macro';kind=1
    if mode==7:name='motion';kind=3
    if mode==8:name='actor';kind=2
    key=state_key(k,z,i,kind)
    b=lookup(books.get(name),key,obs['remaining'])
    if b is None or (r.repeat>=2 and r.last==b and b!=4):return keep()
    return send(b)

