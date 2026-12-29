"""Calibrate confidence cutoffs on independent development episodes. Active round information only."""
from scan27 import *
from functools import lru_cache
@lru_cache(30)
def signals(m,st):
    d=openfile(m,st)
    j=TICKS.index(21)
    x=d['x'][:,j];g=d['g']
    s=predict(x,bank(D27/'listen27.npz'))
    return d['f'][:,j],s,d['q'][:,j],g
def mask(m,st,v):
    f,s,q,g=signals(m,st)
    rule,bc,ppo,raw,cold=s.T
    allow=(f[:,2]<.5)&(f[:,1]>=3)&(f[:,3]<.5)&(rule<.19)
    if v==0:return allow
    if v==1:return allow&(raw<.21)&(q[:,3]<.47)
    if v==2:return allow&(raw<.21)&(q[:,3]<.49)&(bc<.42)
    if v==3:return allow&(raw<.29)&(q[:,3]<.49)&(bc<.62)
    if v==4:return allow&(raw<.10)&(bc<.26)&(q[:,3]<.27)
    if v==5:return allow&(raw>.43)&(q[:,3]>.21)&(bc<.36)
    if v==6:return allow&((ppo+cold)>.56)
    if v==7:return allow&(raw<.28)&(bc<.27)&(q[:,1]<.41)
    if v==8:return allow&(raw<.28)&(cold<.35)&(bc<.30)
    if v==9:return allow&(raw<.30)&(ppo>.62)
    if v==10:return allow&(ppo>.33)&(bc<.38)
def analyse(m,net,variants=(0,1,3,6,8,9)):
    rows=[{}for _ in variants]
    for s in ('chalk','stove'):
        fn=ROOT/'replay'/('fore'+s)/f'{m}_{net}.npz'
        if not fn.exists():return
        with np.load(fn)as p:
            delta=p['scores'][0]-p['y'];g=p['g'];n=len(g)
        for v,z in zip(variants,rows):
            p=mask(m,s,v)
            for h in set(g):z[h]=int(delta[(g==h)&p[:n]].sum())
            if s=='chalk':z['bc']=int(np.count_nonzero(p&(signals(m,s)[-1]=='bc')))
    for v,z in zip(variants,rows):
        print(m,v,*[z[h]for h in ('mid','ppo','cold','pg','fresh','freshmid','bc')])
if __name__=='__main__':
    for m,net in zip((1,4,6,7,9),('plaid_600_0','wall_2700_1','oriel_900_0','carrot_1200_0','scout_3300_1')):analyse(m,net)

