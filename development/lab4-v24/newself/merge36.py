"""Add optional thermal storage edges to an already-solved base graph.

Choose one motion alphabet before building the primary graph. A second view
preserves all existing paths and only expands states adjoining a new edge.
"""
from cadence24b import Shift,Store,Layout,market,rate,staging,bias,solve
from vault35 import pantry
from exchange34 import priced
from copy import copy
from heapq import heappush,heappop
from time import perf_counter
import numpy as np


class Aligned(Store):
    expanded=False
    def jobs(self,a,b,v,w,s):
        if self.expanded:return super().jobs(a,b,v,w,s)
        return Shift.jobs(self,a,b,v,w,s)


class Core(Layout):
    def __init__(self,k,net,cap,scale):
        self.net=c=net
        self.k=k;self.CAP=cap
        self.beta=rate(k)*scale
        self.states=[];self.index={};self.offer={};self.queue=[]
        self.pending=[];self.ptr=[];self.eta=None
        for x in c.at[0]:
            for p in range(c.P):
                if c.cell[x]!=c.cell[p]:
                    z=(x,1<<(p+c.n),3,1,23,23,0)
                    self.offer[z]=-1e6
                    heappush(self.queue,(-1e6,0,0,z))


class Extra(Layout):
    def __init__(self,prior,cap,mode=0):
        prior.finish()
        self.first=prior
        self.mode=mode
        self.k=prior.k
        self.net=copy(prior.net)
        self.net.expanded=True
        self.CAP=cap
        self.beta=prior.beta
        self.cover=0
        self.states=prior.states.copy()
        self.start=len(self.states)
        self.index=prior.index.copy()
        self.offer={};self.queue=[]
        self.pending=[];self.ptr=None;self.eta=None
        self.level=min(5,len(prior.eta)-1)
        self.cost=prior.eta[self.level].min(axis=1).tolist()

    def extend(self,i,z,parent,only):
        seen=set()
        for child,d,r,flip in self.net.edges(z):
            if only and abs(child[-1])<10000:continue
            if child in seen:continue
            seen.add(child)
            if child not in self.index:
                rank=parent+d-self.beta*(r+bias(child)/27)
                if rank<self.offer.get(child,1e6):
                    self.offer[child]=rank
                    heappush(self.queue,(rank,child))
            self.pending.append((i,child,r,d,flip))

    def expose(self,limit):
        if self.pending is None:return
        c=self.net
        while self.cover<min(limit,self.start):
            i=self.cover;self.cover+=1
            z=self.states[i]
            x,m,a,b,v,w,s=z
            if s or (a not in (3,5,9) and b not in (3,5,9)):continue
            if min(v,w)>20 and c.allow==0:continue
            if self.cost[i]>500:continue
            if not any(g for _,_,_,_,g in c.jobs(a,b,v,w,0)if abs(g)>=10000) and not any(g for _,_,_,_,g in c.jobs(b,a,v,w,0)if abs(g)>=10000):
                continue
            parent=self.beta*bias(z)/27
            correction=self.cost[i]+parent-self.level*self.beta
            if self.mode==1:parent+=.40*correction
            elif self.mode==2:parent-=.28*correction
            self.extend(i,z,parent,True)

    def advance(self,limit):
        if self.pending is None:return
        self.expose(self.start)
        while self.queue and len(self.states)<self.start+min(self.CAP,limit):
            value,z=heappop(self.queue)
            if z in self.index:continue
            i=len(self.states)
            self.index[z]=i;self.states.append(z)
            parent=value+self.beta*bias(z)/27
            self.extend(i,z,parent,False)

    def connect(self):
        if self.pending is None:return
        self.advance(self.CAP)
        self.offer=self.queue=None
        idx=self.index
        rows=[]
        prior=self.first
        for i,z,r,d,flip in self.pending:
            j=idx.get(z)
            if j is not None:rows.append((i,j,r,d,flip))
        self.pending=None
        if not rows:
            self.eta,self.policy,self.edges=prior.eta,prior.policy,prior.edges
            return
        edge=np.concatenate((prior.edges,np.asarray(rows,dtype=np.int32)))
        nodes=len(self.states)
        counts=np.bincount(edge[:,0],minlength=nodes)
        empty=np.flatnonzero(counts==0)
        if empty.size:
            dummy=np.zeros((len(empty),5),dtype=np.int32)
            dummy[:,0]=empty;dummy[:,1]=empty;dummy[:,3]=900
            edge=np.concatenate((edge,dummy))
            counts[empty]=1
        self.edges=edge[np.argsort(edge[:,0],kind='stable')]
        self.ptr=np.cumsum(counts)-counts

    def finish(self):
        if self.eta is not None:return
        self.connect()
        if self.eta is None:self.eta,self.policy=solve(self.states,self.edges,self.ptr)
        self.ptr=None


class Plan(Extra):
    def __init__(self,k,cap=90000,lag=2,sh=3,scale=1.12,gap=4,extra=70000,allow=0,mode=0,keep=1,items=(3,5,9),face=False,wide=False):
        start=perf_counter()
        arms=priced(k,sh)if face else market(k,sh)
        local=(pantry if wide else staging)(k,arms,keep,items)
        net=Aligned(k,arms,local,lag,allow,gap)
        core=Core(k,net,cap,scale)
        core.finish()
        firsttime=perf_counter()-start
        super().__init__(core,extra,mode)
        then=perf_counter()
        self.expose(self.start)
        self.seeded=len(self.queue)
        expose=perf_counter()-then
        then=perf_counter()
        self.connect()
        construct=perf_counter()-then
        then=perf_counter()
        self.finish()
        self.times=tuple(round(x,3)for x in (firsttime,expose,construct,perf_counter()-then))
        # Preserve the primary graph as a valid option at each pair of roles.
        for level in range(1,min(len(self.eta),len(core.eta))):
            assert np.all(self.eta[level,:self.start]<=core.eta[level])

