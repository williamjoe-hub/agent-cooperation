"""Send each option model through the same active observation-only switch as the submission."""
from common29 import *
import journey29,profile29,styleTest29,joint29,menu29,waytest29,tides27
from peroption29 import admit
from functools import lru_cache
from dynamics import encode
from journey29 import family,exempt,previous
from menuscore29 import MODE
@lru_cache(12)
def params(label):
    key=label.rstrip('0123456789');step=label[len(key):]
    with np.load(BUILD/'nets'/key/f'net{step}.npz')as z:return tuple(z[j]for j in 'AaBbCcDd')
def install(submission,args):
    specs={};tiers={}
    for item in args:
        m,key,f,code,style=item.split('_')
        if code.isdigit():
            n=key.rstrip('0123456789')
            src=read(BUILD/'nets'/n/'current.json')['config']['load'].replace('\\','/').split('/')
            who=src[-2]+src[-1].replace('net','')
            tiers[who]=key,*MODE[int(code)]
            key=who
        elif code=='j':tiers[key]='joint'
        specs[int(m)]=(key,int(f),int(style))
    class Proposed(profile29.Switch):
        def __init__(self,e,z,spec):
            super().__init__(e,z,spec)
            self.tier=tiers.get(self.name,None)
            if self.tier is not None:self.actor=(joint29.Planner if self.tier=='joint'else menu29.Scored)(e.k,z,e.role)
        def willing(self,k,i,z,t,m,root):
            if self.mode<15:return super().willing(k,i,z,t,m,root)
            w=self.w
            if t<9 or w.strong(6) or min(w.bad)<max(3,t*.105):return False
            r,b,l=self.p.posterior(k,z,i,t,w,root/'coast26_class.npz')
            a,h,u=profile29.vote(self.p,k,z,i,t,w)
            return admit(self.mode,t,a,u,r,l,max(w.ll))
    def play(e,o,old,cfg):
        m=family(e.k)
        if m in specs and e.response.unseen:
            spec=specs[m]
            if m!=2 or not exempt(e.k) or spec[2] in (3,4,8,9,11,12,14) or spec[2]>=15:
                if not hasattr(e,'journey29'):
                    e.journey29=Proposed(e,encode(e.k,o),spec)
                    e.journey29.actor.tier=e.journey29.tier
                return e.journey29.step(e,o,old,m)
        return previous(e,o,old,cfg)
    vanilla=journey29.act
    def action(a,z,t,policy,view):
        if not getattr(a,'tier',None):return vanilla(a,z,t,policy,view)
        if a.tier!='joint':return menu29.act(a,z,t,policy,view,a.tier)
        move=a.move(z,t)if a.pick>=0 else -1
        if move>=0:return move
        x,h=a.features(z,t)
        y=joint29.values(a.k,x,h,policy,view)
        k=int(y.argmax())
        if ((a.tail>=3 and a.tail%4==3)or(a.empty>=28 and a.empty%5==3)or(a.blocked>=7 and t%5==0)):
            y[k]-=100;alt=int(y.argmax())
            if h[alt]>-40:k=alt
        a.pick=k;a.tick=t
        u=a.move(z,t)
        return u if u>=0 else 4
    menu29.model=params
    journey29.weights=waytest29.weights;journey29.act=action
    profile29.models=styleTest29.models
    tides27.play=play

