"""Choose among independent RL actors from episode-local evidence. The selection net was trained on shared-state counterfactuals."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from pace27 import Flow,Studio
from vigil26 import Vigil
from track25 import Track,override
from forkact25 import choose
from sprout25 import load,logits
from dynamics import encode
ROOT=Path(__file__).parent
TEAMS={}
ROUTES={}
@lru_cache(30)
def weights(name):
    return load((ROOT/'act'if '/'in name else ROOT.parent.parent/'lab4-v26'/'src')/(name+'.npz'))
def standard(action,z,t,pre,h,player,perturb):
    x=logits(pre[:len(player[0])],h,player);k=int(x.argmax())
    if perturb and ((action.tail>=3 and action.tail%4==3)or(action.empty>=28 and action.empty%5==3)or(action.blocked>=7 and t%5==0)):
        x[k]-=100;alt=int(x.argmax())
        if h[alt]>-40:k=alt
    action.pick=k;action.tick=t
    u=action.move(z,t)
    return k,u if u>=0 else 4

class Buyer:
    def __init__(self,k,z,i,m,options,net,params):
        self.k=k;self.i=i;self.m=m
        self.team=[(weights(n),j)for n,j in options]
        self.raw=Vigil(k,z,i) if any(j==2 for n,j in options) else None
        self.a=(Studio if m==9 else Flow)(k,z,i)
        self.cap,self.stay,self.dry=map(float,params[:3])
        self.prefs=np.array(params[3:],'f')
        self.net=net
        self.prev=-1;self.start=-99;self.next=0
        self.switched=0;self.checkpoints=0
    def observe(self,z,last,t):
        if self.raw:self.raw.note(z,last,t)
        self.a.note(z,last,t)
    def compare(self,z,t):
        a=self.a;s=z[self.i];q=z[1-self.i]
        x,h=a.features(z,t)
        n=len(self.team);extra=np.zeros((n,31),'f')
        actions=[];picks=[]
        for j,(player,mode) in enumerate(self.team):
            row=extra[j]
            if mode==2:
                pick=-1;u=self.raw.take(z,t,player)
            else:
                pick,u=standard(a,z,t,x,h,player,mode)
                row[pick]=1.
            row[18+u]=1.
            end=self.k.moves[s][u]//4 if u<4 else s//4
            row[24:]=(end==q//4,end==self.k.moves[q][q%4]//4,end==s//4,end==a.past[0],z[2]==z[3],a.blocked>=2,a.empty>29)
            picks.append(pick);actions.append(u)
        obs=np.concatenate((x,extra.ravel()))
        A,b,C,d,E,f=self.net
        y=np.tanh(np.tanh(obs@A+b)@C+d)@E+f
        prefs=y+self.prefs
        if self.prev>=0:prefs[self.prev]+=self.stay
        sel=int(prefs.argmax())
        self.switched+=self.prev>=0 and self.prev!=sel
        self.checkpoints+=1
        self.start=t;self.next=t+int(self.cap);self.prev=sel
        a.pick=picks[sel];a.tick=t
        return actions[sel],obs,y
    def act(self,z,t):
        if t>=self.next or self.dry and self.a.empty>=self.dry and t-self.start>=14:
            return self.compare(z,t)[0]
        p,j=self.team[self.prev]
        if j==2:return self.raw.take(z,t,p)
        a=self.a
        if a.pick>=0:
            u=a.move(z,t)
            if u>=0:return u
        return standard(a,z,t,*a.features(z,t),p,j)[1]

class Match:
    def __init__(self,e,z,cfg,team):
        self.w=Track()
        self.cfg=cfg
        self.b=Buyer(e.k,z,e.role,e.surface24,team,weights(cfg[0]),cfg[1])
        self.started=False
        self.closed=False
    def act(self,e,o,old):
        if self.closed:return old(e,o)
        t=o['step'];w=self.w;z=encode(e.k,o)
        if t:self.b.observe(z,w.last,t)
        if not self.started:
            w.observe(e.k,z,e.role,t)
            if not e.active and t in (21,29,38,52) and not w.strong(6)and min(w.bad)>=max(3,.16*t):
                self.started=True
            elif t>=52:self.closed=True
        if self.started:return w.sent(e,override(e,self.b.act(z,t)),20)
        w.last=int(old(e,o))
        return w.last
def run(e,o,old,cfg,team):
    if not hasattr(e,'picks27'):e.picks27=Match(e,encode(e.k,o),cfg,team)
    return e.picks27.act(e,o,old)
def play(e,o,old):
    m=e.surface24
    if m not in ROUTES:return old(e,o)
    return run(e,o,old,ROUTES[m],TEAMS[m])
def trial(e,o,old,etc):
    from select27 import TEAMS,parameters
    net,at,variant=etc
    m=e.surface24
    return run(e,o,old,(net+'/net'+at,parameters(m,int(variant))),TEAMS[m])
