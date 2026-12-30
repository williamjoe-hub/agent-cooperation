"""Plan concurrent station visits, including set-down and later retrieval.

This pass builds a graph from board geometry. Its temporal state records which
cook just used a station, every legal position of the other cook, two hands,
both pot clocks, and up to eight buffer counters. Empty-hand actions are
allowed during cooking. A stored item may be retrieved by either cook.
"""
from array import array
from functools import lru_cache
from heapq import heappop,heappush
import numpy as np
from cadence24 import Motion, Shift
from dynamics import step, encode
from transfer8 import realized

# Material key. Low ten bits store pot clocks, then two four-bit hand codes,
# then two bits per counter. The hand code tracks how many storage stages an item has passed.
HIGH=36
MAT=1<<HIGH
MASK=MAT-1
HANDS=(0,0,0,1,0,2,0,0,0,3)
CREDIT=(0,1,1,24,0,3,3,26,0,5,5,28)
POTS=(18,)*21+(12,6,0)
HOT=(20,)*21+(21,22,23)
KIND=(0,1,2,3)*3
REWARD=128
REVERSE=64
OFFSET=256


class Network(Motion):
    """Small exact movement tables for every relative position."""
    reconstruct=Shift.reconstruct

    def __init__(self,k,layout,food=3,dishes=2,early=23,lag=0,maxslots=8,gap=64):
        sites=tuple(layout)
        super().__init__(k,sites)
        self.layout=layout
        self.chosen={c:index for index,c in enumerate(sites)}
        self.frame_id={}
        self.poses=[]
        self.arrive=[]
        self.jobs={}
        self.lag=lag
        self.maxslots=maxslots
        self.gap=gap
        active=list(k.plates)
        out=[[] for _ in range(8)]
        self.incoming=[]
        for i,c in enumerate(sites):
            receive=[0]
            for h in range(1,4):
                late=bool(layout[c] & (1<<(h+4)))
                receive.append(h+(8 if late else 4))
                if late or layout[c] & (1<<h):
                    out[h].append((i,h<<(i*2)))
                    if late:out[h+4].append((i,h<<(i*2)))
                    if h==2:active.append(c)
            self.incoming.append(receive)
        self.shelve=out
        self.maxfood=food
        self.maxdish=dishes
        self.early=early
        self.finish=[]
        # When neither hand has a plate, every possible pickup must precede
        # the next scoop. A timer shorter than that walk no longer matters.
        for pot,scale in zip(k.pots,(32,1)):
            shortest=min(19,min(k.link[c,pot]for c in active))
            dec=[]
            for low in (0,shortest):
                dec.append(tuple(tuple((j if j>20 else max(0,j-d) if j-d>low else 0)*scale for d in range(64))for j in range(24)))
            dec.append(tuple(((j-1 if j>20 else 23)*scale,)*64 for j in range(24)))
            self.finish.append(dec)

    def frame(self,x,m):
        key=(x,m)
        idx=self.frame_id.get(key)
        if idx is None:
            idx=self.frame_id[key]=len(self.poses)
            self.poses.append(key)
            self.arrive.append([None]*(42*self.n))
        return idx

    def at_start(self,x,y):
        return self.frame(x,1<<(self.n+y))*MAT

    def translate(self,z):
        x,y,a,b,(v,w),items=z
        shelves=0
        for c,h in items:
            if c not in self.chosen or not self.layout[c]&(17<<HANDS[h]):return None
            shelves|=HANDS[h]<<(2*self.chosen[c])
        v=v+1 if v<=20 else v
        w=w+1 if w<=20 else w
        return self.at_start(self.ix[x],self.ix[y])+(shelves<<18)+(HANDS[a]<<14)+(HANDS[b]<<10)+(v<<5)+w

    def visits(self,index,g):
        f=self.n
        x,ms=self.poses[index]
        rest,y=divmod(g,2*f)
        j=y%f
        early=int(y>=f)
        r=[]
        if early and not rest and ms>>j&1:
            r.append((self.at_start(j,x),0))
        start,reach=self.addr(x,ms>>f)[y]
        t=max(start,rest-1)
        pre=reach[min(t,self.limit)]
        if pre:
            post=self.shift(j,pre)
            mask=(1<<f)-1
            frame=self.frame(j,(post<<f)|(pre&mask))
            r.append((frame*MAT,t+1))
            for u in range(t+1,min(t+1+self.lag,self.limit+1)):
                pre=reach[u]
                if pre&~post:
                    post=self.shift(j,pre)
                    frame=self.frame(j,(post<<f)|(pre&mask))
                    r.append((frame*MAT,u+1))
                else:
                    post=self.shift(j,post)
        self.arrive[index][g]=r
        return r

    def tasks(self,material):
        a=(material>>14)&15
        b=(material>>10)&15
        v=(material>>5)&31
        w=material&31
        s=material>>18
        hot=(v<=20)+(w<=20)
        need=max(0,v-20)+max(0,w-20)
        bowls=(KIND[a]==2)+(KIND[b]==2)
        food=(KIND[a]==1)+(KIND[b]==1)
        level=CREDIT[a]+CREDIT[b]+POTS[v]+POTS[w]
        stored=[]
        for i in range(len(self.layout)):
            h=(s>>(2*i))&3
            if h:
                food+=h==1
                bowls+=h==2
                level+=CREDIT[self.incoming[i][h]]-1
                stored.append((i,h))
        result=[]
        for x,y,off,flags in ((a,b,0,0),(b,a,self.n,REVERSE)):
            def offer(site,held,stock=s,change=-1,delay=0):
                st=(stock<<18)+(held<<14)+(y<<10)
                no_dish=int(KIND[y]!=2 and KIND[held]!=2)
                u=2 if change==0 else no_dish
                q=2 if change==1 else no_dish
                tag=flags+(REWARD if site==2 else 0)
                for target in self.at[site]:
                    result.append((target+off,delay,st,u,q,tag))
            h=KIND[x]
            if not h:
                if food<need or (hot and food<self.maxfood):offer(0,1)
                if bowls<self.maxdish and (hot>bowls or self.early>=23 or (not bowls and min(v,w)<=self.early)):offer(1,2)
                for i,h in stored:
                    offer(5+i,self.incoming[i][h],s^(h<<(2*i)))
            else:
                if h==1:
                    if v>20:offer(3,0,change=0)
                    if w>20:offer(4,0,change=1)
                elif h==2:
                    if v<=20:offer(3,3,change=0,delay=1)
                    if w<=20:offer(4,3,change=1,delay=2)
                else:offer(2,0)
                if x<8 and len(stored)<self.maxslots:
                    for i,bit in self.shelve[x]:
                        if not s>>(i*2)&3:offer(5+i,0,s|bit)
        self.jobs[material]=(level,result)
        return level,result

    def next_steps(self,state):
        index=state>>HIGH
        v=(state>>5)&31
        w=state&31
        key=(state&(MASK-1023))+(HOT[v]<<5)+HOT[w]
        item=self.jobs.get(key)
        if item is None:item=self.tasks(key)
        size=2*self.n
        cache=self.arrive[index]
        A,B=self.finish
        for y,wait,stock,u,q,tag in item[1]:
            if wait:y+=(v if wait==1 else w)*size
            options=cache[y]
            if options is None:options=self.visits(index,y)
            dec1,dec2=A[u][v],B[q][w]
            for pose,d in options:
                yield pose+stock+dec1[d]+dec2[d],tag+d


class Factory(Network):
    """Expand a shelf selection and price every requested order count."""
    def __init__(self,k,layout,food=3,dishes=2,early=23,lag=0,cap=320000,maxslots=8,gap=64):
        super().__init__(k,layout,food,dishes,early,lag,maxslots,gap)
        self.cap=cap
        self.states=[]
        self.index={}
        self.pointer=array('I',[0])
        self.links=array('I')
        self.rank=array('B')
        self.ready=False
        self.closed=False
        self.failed=False
        self.table=None
        for x in self.at[0]:
            for y in range(self.P):
                if self.cell[x]==self.cell[y]:continue
                z=self.at_start(x,y)+(1<<14)+(23<<5)+23
                self.index[z]=len(self.states)
                self.states.append(z)

    def expand(self,budget):
        if self.closed:return
        states=self.states
        ids=self.index
        ptr=self.pointer
        add=self.links.append
        jobs=self.jobs
        A,B=self.finish
        visits=self.visits
        size=2*self.n
        frames=self.arrive
        end=len(self.rank)+budget
        i=len(self.rank)
        while i<end and i<len(states):
            z=states[i]
            index=z>>HIGH
            v=(z>>5)&31
            w=z&31
            key=(z&(MASK-1023))+(HOT[v]<<5)+HOT[w]
            item=jobs.get(key)
            if item is None:item=self.tasks(key)
            self.rank.append(item[0])
            cache=frames[index]
            for y,wait,stock,u,q,tag in item[1]:
                if wait:y+=(v if wait==1 else w)*size
                options=cache[y]
                if options is None:options=visits(index,y)
                dec1,dec2=A[u][v],B[q][w]
                for pose,d in options:
                    child=pose+stock+dec1[d]+dec2[d]
                    j=ids.get(child)
                    if j is None:
                        j=len(states)
                        if j>=self.cap:continue
                        states.append(child)
                        ids[child]=j
                    add((j<<8)+tag+d)
            ptr.append(len(self.links))
            i+=1
            if len(self.links)>self.cap*12:
                self.failed=self.closed=True
                return
        if i==len(states):self.closed=True

    def prepare(self):
        if self.failed or self.table is not None:return
        if not self.closed:
            self.failed=True
            return
        n=len(self.states)
        ptr=np.frombuffer(self.pointer,dtype=np.uint32)
        links=np.frombuffer(self.links,dtype=np.uint32)
        rank=np.frombuffer(self.rank,dtype=np.uint8)
        order=rank.max()-rank
        count=np.bincount(order)
        seq=np.argsort(order,kind='stable')
        self.levels=[]
        self.table=np.full((32,n,2),9999,dtype=np.int16)
        self.table[0]=0
        self.solved=0
        offset=0
        for total in count:
            rows=seq[offset:offset+total]
            offset+=total
            start=ptr[rows]
            lengths=(ptr[rows+1]-start).astype(np.int32)
            if not len(rows):continue
            good=lengths>0
            rows=rows[good];start=start[good];lengths=lengths[good]
            if not len(rows):continue
            low=np.cumsum(lengths,dtype=np.int32)-lengths
            ids=np.arange(int(low[-1]+lengths[-1]),dtype=np.int32)
            ids+=np.repeat(start.astype(np.int32)-low,lengths)
            graph=links[ids].astype(np.int32)
            cost=(graph&63).astype(np.int16)
            dst=((graph>>8)-n*((graph>>7)&1))*2
            pos=(graph>>6)&1
            # Process the two possible role orders as separate, contiguous reductions.
            indices = np.concatenate((dst+pos,dst+1-pos)) + 2*n
            weight = np.concatenate((cost,cost+(cost==0).astype(np.int16)*900))
            points = np.concatenate((low,low+len(cost)))
            self.levels.append((rows,indices,weight,points))

    def solve(self,layers):
        if self.failed or self.ready:return
        if self.table is None:self.prepare()
        if self.failed:return
        for _ in range(layers):
            prev=self.solved
            self.solved+=1
            cur=self.table[self.solved]
            # Deliveries look up the preceding order-count layer. All other
            # events lead to later progress in the current layer.
            both=self.table[prev:self.solved+1].reshape(-1)
            for rows,idx,weight,low in self.levels:
                values=np.minimum.reduceat(both[idx]+weight,low)
                np.minimum(values,9999,out=values)
                cur[rows]=values.reshape(2,-1).T
            if self.solved==31 or int(cur.min())>400:
                self.ready=True
                self.levels=None
                break

    def find(self,z,old,h,best,limit=400):
        if self.failed or self.table is None:return ()
        answer=None
        goal=best+1
        pile=[]
        seen={}
        serial=0
        def insert(key,t,role,n,back,prefix):
            nonlocal answer,goal,serial
            if t>h or key is None:return
            token=(key,role,n)
            if seen.get(token,999)<=t:return
            seen[token]=t
            j=self.index.get(key)
            if j is not None:
                count=goal-n
                eta=self.table
                if 0<count<=self.solved and eta[count,j,role]<=h-t:
                    while count<self.solved and eta[count+1,j,role]<=h-t:count+=1
                    goal=n+count+1
                    answer=j,count,role,back,prefix
                return
            if t<110 and t+12<h:
                serial+=1
                heappush(pile,(t-25*n,t,serial,key,role,n,back,prefix))
        state=z;count=0
        for t,moves in enumerate(old[:53]):
            if t==0 or 5 in old[t-1]:
                insert(self.translate(state),t,0,count,None,t)
            state,n=step(self.k,state,*moves);count+=n
        for _ in range(limit):
            if not pile:break
            _,t,_,key,r,n,back,prefix=heappop(pile)
            if t!=seen[key,r,n]:continue
            for child,tag in self.next_steps(key):
                d=tag&63
                if r and not d:continue
                f=(tag>>6)&1
                insert(child,t+d,r^f,n+(tag>>7),((child,key,d,f),back),prefix)
        if answer is None:return ()
        j,count,r,back,prefix=answer
        seq=[]
        while back:
            entry,back=back
            seq.append(entry)
        seq.reverse()
        while count>0 and len(seq)<h*2:
            due=int(self.table[count,j,r])
            for i in range(self.pointer[j],self.pointer[j+1]):
                edge=self.links[i]
                d=edge&63
                if r and not d:continue
                q=edge>>8
                f=(edge>>6)&1
                delta=(edge>>7)&1
                if due==d+int(self.table[count-delta,q,r^f]):
                    seq.append((self.states[q],self.states[j],d,f))
                    j,count,r=q,count-delta,r^f
                    break
            else:return ()
        if count:return ()
        poses=self.poses
        timeline=[(poses[q>>HIGH],poses[p>>HIGH],d,f)for q,p,d,f in seq]
        return old[:prefix]+self.reconstruct(timeline)

    def improve(self,z,old,h,option):
        best=realized(self.k,z,old,h,option)
        path=self.find(z,old,h,best)
        if not path or len(path)>h:return old
        served=0
        for a,b in path:
            z,r=step(self.k,z,a,b)
            served+=r
        return path if served>best else old





