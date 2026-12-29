class Layout:
    """The partial graph and cost table depend only on stationary map geometry."""
    CAP=90000

    def __init__(self,k):
        self.k=k
        self.beta=rate(k)*1.12
        arms=market(k,3)
        self.net=c=Shift(k,arms,2,3)
        self.states=[]
        self.index={}
        self.offer={}
        self.queue=[]
        self.pending=[]
        self.ptr=[]
        self.eta=None
        # Begin at an onion pickup with an arbitrary second cook. Arrival
        # masks for the actual episode will be derived separately at adoption.
        for x in c.at[0]:
            for p in range(c.P):
                if c.cell[x]!=c.cell[p]:
                    z=(x,1<<(p+c.n),3,1,23,23,0)
                    self.offer[z]=-1e6
                    heappush(self.queue,(-1e6,0,0,z))

    def advance(self,limit):
        if self.eta is not None or self.queue is None:return
        limit=min(limit,self.CAP)
        offer,queue,states=self.offer,self.queue,self.states
        index,pending,ptr=self.index,self.pending,self.ptr
        beta=self.beta
        edges=self.net.edges
        while queue and len(states)<limit:
            _,t,n,z=heappop(queue)
            if z in index:continue
            index[z]=len(states)
            states.append(z)
            ptr.append(len(pending))
            used=set()
            for child,d,r,flip in edges(z):
                if child in used:continue
                used.add(child)
                if child not in index:
                    tt,nn=t+d,n+r
                    rank=tt-beta*(nn+bias(child)/27)
                    if rank<offer.get(child,1e6):
                        offer[child]=rank
                        heappush(queue,(rank,tt,nn,child))
                pending.append((child,r,d,flip))

    def connect(self):
        if self.queue is None:return
        self.advance(self.CAP)
        self.offer=self.queue=None
        self.ptr.append(len(self.pending))
        links=[]
        ptr=[]
        ids=self.index
        pending=self.pending
        for i,start in enumerate(self.ptr[:-1]):
            ptr.append(len(links))
            for e in range(start,self.ptr[i+1]):
                child,reward,d,flip=pending[e]
                j=ids.get(child)
                if j is not None:
                    links.append((i,j,reward,d,flip))
            if ptr[-1]==len(links):
                links.append((i,i,0,900,0))
        self.pending=None
        self.ptr=ptr
        self.edges=np.asarray(links,dtype=np.int32)

    def finish(self):
        if self.eta is None:
            self.connect()
            self.eta,self.policy=solve(self.states,self.edges,self.ptr)
            self.ptr=None

    def bridge(self,z,old,h,best,cap=440,window=52,full=True):
        """Connect this episode's actual position to a better continuation."""
        k=self.k
        c=self.net
        goal=best+1
        answer=None
        pile=[]
        memo={}
        eta=self.eta

        def add(state,t,n,r,back,prefix):
            nonlocal answer,goal
            if t>h:return
            key=state,r,n
            if t>=memo.get(key,999):return
            memo[key]=t
            i=self.index.get(state)
            if i is not None:
                x=goal-n
                if 0<x<len(eta) and eta[x,i,r]<=h-t:
                    count=x
                    while count+1<len(eta) and eta[count+1,i,r]<=h-t:
                        count+=1
                    answer=i,r,count,back,prefix
                    goal=n+count+1
                if eta[min(3,len(eta)-1),i,r]<450:return
            if t<110 and t<h-15:
                score=t-self.beta*.92*(n+bias(state)/27)
                heappush(pile,(score,t,len(memo),n,r,state,back,prefix))

        w=z;n=0
        for t,ab in enumerate(old[:window+1]):
            if not w[5] and (t==0 or 5 in old[t-1] or (not pile and not memo)):
                add(c.translate(w),t,n,0,None,t)
            w,d=step(k,w,*ab)
            n+=d
        for _ in range(cap):
            if not pile or (answer and not full):break
            _,t,_,n,role,prev,back,prefix=heappop(pile)
            if t>memo[prev,role,n]:continue
            for child,d,orders,flip in c.edges(prev):
                if not d and role:continue
                add(child,t+d,n+orders,role^flip,((child,prev,d,flip),back),prefix)
        if not answer:return best,()
        i,r,count,back,prefix=answer
        seq=[]
        while back:
            row,back=back
            seq.append(row)
        seq.reverse()
        while count>0 and len(seq)<=h*2:
            p=self.policy[count,i,r]
            if p<0:return best,()
            _,j,x,d,f=self.edges[p].tolist()
            if d>h or (not d and r):return best,()
            seq.append((self.states[j],self.states[i],d,f))
            count-=x
            r^=f
            i=j
        if count>0:return best,()
        result=old[:prefix]+c.reconstruct(seq)
        return goal-1,result


@lru_cache(1)
def layout(k):
    # Leave unrelated layouts on their existing planners.
    sites=k.onions+k.plates+k.goals+k.pots
    if len(k.floor)+sum(d==1 for p in sites for d in k.dist[p].values())>64:
        return None
    return Layout(k)


def improve(plan,z,old,h,option):
    # Reproduce the ordinary controller's fallback before accepting a change.
    best=realized(plan.k,z,old,h,option)
    value,path=plan.bridge(z,old,h,best)
    if not path or len(path)>h or value<=best:
        return old
    served=0
    for a,b in path:
        z,n=step(plan.k,z,a,b)
        served+=n
    return path if served>best else old


PULSES={8:0,10:20000,12:40000,14:60000,16:80000,18:100000,20:-1,22:-2}
ADOPT=25

class Team(Prior):
    def pair(self,obs):
        t=obs['step']
        if ((t in PULSES or t==ADOPT) and self.k is not None and self.start==0
                and t<len(self.actions) and eligible(self.k)):
            plan=layout(self.k)
            if plan is not None:
                if t==ADOPT:
                    plan.finish()
                    new=improve(plan,encode(self.k,obs),self.actions[t:],400-t,self.option)
                    self.actions=self.actions[:t]+new
                elif PULSES[t]>=0:
                    plan.advance(PULSES[t])
                elif PULSES[t]==-1:
                    plan.connect()
                else:
                    plan.finish()
        return super().pair(obs)



