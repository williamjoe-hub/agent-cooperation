"""Finite-state control for productive periods under an observed stochastic collaborator.

A locally learned population provided the stochastic transition probabilities during
training. This controller sees only the current game. When a rollout reaches a rare
state, a congestion point, or an unproductive loop, defer to the option policy.
"""
from pathlib import Path
from rail25 import fetch

ROOT=Path(__file__).parent
CONFIG={1: ('shade', 0.54, 64), 7: ('crest', 0.4, 2)}
def accept(m,posterior):
    spec=CONFIG.get(m)
    if not spec:return False
    _,_,p,g,c=map(float,posterior)
    floor=spec[1]
    return p>floor and (floor>=0 or c<.33 and g<.085)
def suggest(a,z,t,m):
    name,_,cfg=CONFIG[m]
    if a.tail>=5 or a.blocked>=3:return
    if cfg&64 and a.tail>=2:return
    if cfg&1 and a.empty>=26:return
    if cfg&2 and t<296:return
    if cfg&4 and t<=300 and a.empty<10:return
    if cfg&8 and z[a.i+2]!=1:return
    if cfg&16 and a.empty>=40:return
    if cfg&128 and t>=300:return
    view=ROOT/('stochastic28_%s_%d.npz'%(name,m))
    u=fetch(a.k,z,a.i,view,0 if cfg&32 else 400-t)
    if u is None or (u==a.last and a.tail>=2 and u!=4):return
    a.pick=-1
    return u
