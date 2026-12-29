"""Cumulative predictive log likelihood of compatible actions from visible transitions.

The models are local supervised policies from the training pool. Geometry and
the current public state determine the menu. Entries in Est.cum are balanced,
delivery, patient, pose, distance, direct in this order. All history is local
to the current episode.
"""
from functools import lru_cache
from pathlib import Path
import math
import numpy as np
from dynamics import step
from cross import routes
from sense24 import rule

NEUTRAL = (0.,)*9

@lru_cache(2)
def load(path):
    with np.load(path,allow_pickle=False) as arr:
        def member(g,u):
            k='p%d_%d_'%(g,u)
            w=tuple(arr[k+str(t)] for t in range(6))
            temp,noise=arr[k+'scale'].tolist()
            return w,temp,noise
        return tuple(tuple(member(g,u) for u in range(3)) for g in range(3))

@lru_cache(1)
def net():
    return load(Path(__file__).with_name('likelihood24.npz'))

def encode_menu(k, z, i, t, nav):
    """Describe work options using only the currently observed state."""
    s, q, h, mate, pots, items = z[i], z[1-i], z[2+i], z[3-i], z[4], z[5]
    occupied = dict(items)
    count = lambda typ: sum(v == typ for _,v in items)
    reach = routes(k,s) if nav == "distance" else None
    d = k.dist
    free = [c for c in k.bridge if c not in occupied]
    f = [i, s in k.feed, bool(k.bridge), k.ring, t > 365]
    for hand in (h, mate):
        f.extend(hand == n for n in (1,3,5,9))
    for p in (pots+(24,))[:2]:
        f.extend([p == n for n in (0,21,22,23)])
        f.extend((p <= 20, min(20,p) / 20))
    req = sum(max(0,p-20) for p in pots)
    f.extend([count(3)/3, count(3)>=2, count(5)>0, count(9)>0, len(items)/5,
              bool(req), min(pots)<=20, len(free)/4, len(free)>1, bool(free),
              (count(3)+(mate==3)) >= req, sum(p<=20 for p in pots)/2,
              mate==1 and q not in k.feed, req/6, min(pots)/23])
    f.extend(x//4 == q//4 for x in k.moves[s][:4])
    f.extend(x//4 != s//4 for x in k.moves[s][:4])
    # The first six slots let the model express waiting, exploration and detours.
    actions = [0,1,2,3,4,5]
    def add(sites, bonus=None):
        best, a, dist = None, -1, 0.0
        for c in sites:
            if s not in d[c]:
                continue
            if reach is not None:
                ds, action = reach[c]
                ds *= .1
            else:
                ds, action = d[c][s], k.first[c][s]
            key = (ds + (bonus[c] if bonus else 0.0), c)
            if best is None or key < best:
                best, a, dist = key, action, ds
        actions.append(a)
        f.extend((a>=0, dist/12, a==5, 0<=a<4 and k.moves[s][a]//4==q//4))
    add(k.onions)
    add(k.plates)
    add(k.goals)
    for v in (3,5,9):
        add(c for c,item in items if v==item)
    add(c for c in k.counters if c not in occupied)
    add(free)
    add(free,k.relay)
    available = {c:t for c,t in zip(k.pots,pots) if t>20}
    cooking = {c:t for c,t in zip(k.pots,pots) if t<=20}
    add(available)
    add(available,{c:5*(v-21) for c,v in available.items()})
    add(available,{c:7*(v-21)+1.5*k.pot_cost[c] for c,v in available.items()})
    add(cooking)
    add(cooking,{c:.2*v for c,v in cooking.items()})
    add(cooking,{c:.1*v for c,v in cooking.items()})
    add(cooking,{c:max(0,v+1-d[c].get(s,99))+.1*v for c,v in cooking.items()})
    for pose in (s,q):
        trip = min((d[b][pose]+k.link[b,p] for b in k.plates+tuple(c for c,v in items if v==5)
                    if pose in d[b] for p in cooking), default=99)
        f.extend((min(20,trip)/20, trip<=min(pots), trip+5<=min(pots)))
    return f, actions

def feature(k, z, i, t):
    """First steps to several independent candidate tasks; no teacher action."""
    s, r, h, g, pots, items = z[i], z[1 - i], z[2 + i], z[3 - i], z[4], z[5]
    loose = dict(items)
    dist = k.dist
    here = s in k.feed
    f = [i, float(here), bool(k.bridge), k.ring, t > 365]
    for held in (h, g):
        f.extend([held == x for x in (1, 3, 5, 9)])
    for p in (pots + (24,))[:2]:
        f.extend((p == 0, p == 21, p == 22, p == 23, p <= 20, min(20, p) / 20))
    f.extend(
        (
            sum(hh == 3 for c, hh in items) / 3,
            any(hh == 5 for c, hh in items),
            any(hh == 9 for c, hh in items),
            len(items) / 4,
            max(pots) > 20,
            min(pots) <= 20,
        )
    )
    f.extend(n // 4 == r // 4 for n in k.moves[s][:4])
    f.extend(n // 4 != s // 4 for n in k.moves[s][:4])
    f.extend(s % 4 == d for d in range(4))

    def add(candidates, wait=0):
        if not candidates:
            f.extend(NEUTRAL)
            return
        _, c = min(candidates)
        a = k.first[c][s]
        f.extend((1, dist[c][s] / 12, wait / 20))
        f.extend(a == d for d in range(6))

    def closest(cs):
        add([(dist[c][s], c) for c in cs if s in dist[c]])

    closest(k.onions)
    closest(k.plates)
    closest(k.goals)
    for typ in (3, 5, 9):
        closest(c for c, v in items if v == typ)
    closest(c for c in k.counters if c not in loose)
    add(
        [
            (dist[c][s] + 0.9 * k.relay[c], c)
            for c in k.bridge
            if c not in loose and s in dist[c]
        ]
    )
    fill = [(p, m) for p, m in zip(k.pots, pots) if m > 20 and s in dist[p]]
    cook = [(p, m) for p, m in zip(k.pots, pots) if m <= 20 and s in dist[p]]
    closest(p for p, _ in fill)
    add([(dist[p][s] + (m - 21) * 5, p) for p, m in fill])
    add([(max(dist[p][s], m + 1) + 0.12 * m, p) for p, m in cook], min(pots))
    add([(dist[p][s], p) for p, m in cook], min(pots))
    return f

def movement(k,z,j,t,model,options):
 rows=[]
 for n,group in enumerate(model):
  if n<2:f,m=encode_menu(k,z,j,t,'pose' if n==0 else'distance')
  else:f=feature(k,z,j,t);m=range(6)
  x=np.asarray(f,'f')
  choices=[s for s,v in enumerate(m)if v in options]
  excluded=[s for s,v in enumerate(m)if v<0]
  prob=0.
  act_noise=sum(v<5 for v in options)/5.
  for weights,temp,noise in group:
   a,b,c,d,e,h=weights
   v=np.maximum(np.maximum(x@a+b,0)@c+d,0)@e+h
   if n!=2:v[[0,1,2,3,5]]-=2.7;v[excluded]=-90.
   v=np.exp((v-v.max())/temp)
   prob+=noise*act_noise+(1-noise)*float(v[choices].sum()/max(1.e-7,v.sum()))
  rows.append(prob/len(group))
 return rows

class Est:
 def __init__(self,models=None):
  self.models=models if models is not None else net()
  self.cum=[0.]*6;self.n=0;self.moves=0
 def obs(self,k,o,z,i,last,t):
  if o is None:return
  j=1-i;s=o[j];h=o[2+j];v=o[2+i];cell=o[i]//4
  if h!=z[2+j]:acts=(5,)
  elif z[j]!=o[j]:acts=(z[j]%4,)
  else:acts=tuple(b for b in range(6) if step(k,o,*((b,last)if i else(last,b)))[0]==z)
  if not acts:return
  n=sum(u<5 for u in acts);pr=[]
  for g in range(3):
   b,p=rule(k,s,h,v,o[4],o[5],cell,g)
   pr.append(.2*p*n+(1-p)*(b in acts))
  pr+=movement(k,o,j,t-1,self.models,acts)
  self.cum=[a+math.log(max(.0008,x)) for a,x in zip(self.cum,pr)]
  self.n+=1
