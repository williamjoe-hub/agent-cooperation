"""Finite-horizon GPU value iteration offline. No GPU or training peers in the submission."""
from setup30 import *
import cuda30 as gpu
from oartrain30 import locate,allowed,tr
import math,os,time,argparse,zlib
DEST=HOME/'tidal'
WALL='W'
def roster(m,group):
    strong=['live0-96','live1-96','live2-96','live4-96','live5-96','live6-96',
        'live4-128','live5-128','live6-128','live2-64','live3-64','live0-64','live4-64','live6-64']
    middle=[f'live{x}-{y}'for x in range(7)for y in (32,64)]
    extra=[f'mix{k}-{j}'for k in (118,119,120,121,131,132,133,134) for j in (112,208,384,544,576,768)]
    if group=='pass':
        batch=[f'live{r}-{t}'for r in (36,37,42,43,45,46,47,48,52,53,54,55,56,57,58,59,60,61,62,63)for t in (48,96,192)]
    elif group=='join':
        batch=[f'live{r}-{t}'for r in (36,37,42,43,45,46,47,54,55,58,59,60,61)for t in (32,96,160)]+strong
    elif group=='pure':batch=strong
    elif group=='mid':batch=middle
    elif group=='soft':batch=extra
    elif group=='quick':batch=strong[:3]
    elif group=='single':batch=strong[:1]
    elif group=='hard':batch=tr.names(m,'rotary')
    elif group=='pg':batch=tr.names(m,'raw')
    elif group=='common':batch=strong+middle[::2]+extra[::3]
    else:raise KeyError(group)
    peers=[k for k in batch if allowed(m,k)and locate(m,k).is_file()]
    assert peers and all(not q.startswith(('live64','live65','live66','live67','live70','spar','mix15'))for q in peers)
    return peers
def face(c):
    return {'O':1,'B':2,'W':3,'X':4,' ':0}.get(c)
class Map:
    def __init__(self,m,mode=1,boxes=(),active=None,side=0):
        self.m=m
        a=public()[m]['grid'];w=len(a[0]);g=''.join(a);self.g=g
        self.pots=[i for i,c in enumerate(g)if c=='P']
        self.shelves=list(boxes)
        assert all(g[c]=='W'for c in boxes)
        self.active=list(range(len(self.pots))) if active is None else list(active)
        self.pt=23**len(self.active)
        self.off=d=(-w,w,1,-1)
        def kind(u):
            q=u//4+d[u%4]
            if q in self.shelves:return 7+self.shelves.index(q)
            if g[q]!='P':return face(g[q])
            j=self.pots.index(q)
            return 5+self.active.index(j)if j in self.active else 0
        self.side=side
        coords=[4*i+j for i,c in enumerate(g)if c==' 'for j in range(4)]
        mine=[q for q in coords if (q//4%w>w//2)==side]
        self.other=v=[q for q in coords if q not in mine]
        # When a pose has no interaction, we can share the continuation over
        # equivalent orientations on our side. Preserve all collaborator headings.
        buckets={}
        for q in mine:
            code=kind(q)
            key=(q//4,code if mode>=1 and code not in (0,3)else 0)if mode else (q,-1)
            buckets.setdefault(key,[]).append(q)
        self.own=own=list(buckets.values())
        self.nu=len(own);self.nv=len(v);self.nt=self.pt*3**len(self.shelves)
        self.numrows=self.nu*self.nv
        self.length=self.numrows*16*self.nt
        self.si=si=np.full(len(g)*4,-1,'i')
        self.qi=qi=si.copy()
        for p,poses in enumerate(own):si[poses]=p
        qi[v]=range(len(v))
        self.poses=us=[next((q for q in row if kind(q)!=3),row[0])for row in own]
        def advance(u,a):
            if a==4:return u
            dest=u//4+d[a]
            return (dest if g[dest]==' 'else u//4)*4+a
        shift=np.full((len(si),5),-1,'i')
        for q in coords:shift[q]=[advance(q,j)for j in range(5)]
        s,q=np.repeat(us,len(v)),np.tile(v,len(us))
        self.pen=np.zeros((len(s),5),dtype="i")
        self.move=np.zeros((len(s),5,5),'i');self.touch=np.array([kind(i)+kind(j)*16 for i,j in zip(s,q)],'i')
        for i in range(5):
            for j in range(5):
                a=shift[s,i];b=shift[q,j]
                hit=(a//4==b//4)|((a//4==q//4)&(b//4==s//4))
                info=(a//4!=s//4).astype('i')*2+(b//4!=q//4).astype('i')
                self.pen[:,i]+=(hit*info)<<(j*2)
                if j==4:self.pen[:,i]+=(a//4==q//4).astype('i')<<10
                left=np.where(hit,s//4*4+a%4,a)
                right=np.where(hit,q//4*4+b%4,b)
                self.move[:,i,j]=(si[left]*self.nv+qi[right])*16*self.nt
        assert self.move.min()>=0 and self.move.max()<self.length
        self.timers=np.array([[int(j//(23**self.active.index(p))%23)if p in self.active else 22 for p in range(len(self.pots))]for j in range(self.nt)],'i')
        self.timers+=self.timers>=20
    def net(self,key,iteration=0,late=False):
        g=self.g
        raw=tr.pad(locate(self.m,key),len(g))
        w,a,b,c,y,z=np.split(raw,np.cumsum([len(g)*26*96,96,96*96,96,96*6]))
        w=w.reshape(len(g),26,96)
        a=a.copy()
        for ix,ch in enumerate(g):
            lane={'W':11,'O':12,'B':14,'P':10,'X':15}.get(ch)
            if lane is not None:a+=w[ix,lane]
        if late:a+=w[:,25].sum(0)
        def embed(p,j):
            shifts=np.zeros((len(p),4,96),'f')
            for i,u in enumerate(p):
                k=w[u//4];base=k[j]+k[2+4*j+u%4]
                shifts[i]=base
                shifts[i,1]+=k[23];shifts[i,2]+=k[22];shifts[i,3]+=k[21]+k[18]*3
            return shifts
        sel=[row[(iteration+3*row[0]//4)%len(row)]for row in self.own]
        ours=embed(sel,1)
        theirs=embed(self.other,0)
        state=np.tile(a,(self.nt,1))
        for l,p in enumerate(self.pots):
            t=self.timers[:,l,None];k=w[p]
            state+=np.where(t>=20,(23-t)*k[16],3*k[18]+k[20]*t+(t==0)*k[21])
        for i,counter in enumerate(self.shelves):
            present=(np.arange(self.nt)//(self.pt*3**i))%3
            state[present==1]+=w[counter,23]-w[counter,11]
            state[present==2]+=w[counter,22]-w[counter,11]
        return ours,theirs,state,b,c,np.pad(y.reshape(96,6),((0,0),(0,2))),z
    def key(self,s,q,h,v,ts,items=()):
        u=self.si[s]*self.nv+self.qi[q]
        t=sum((ts[j]-int(ts[j]>20))*23**r for r,j in enumerate(self.active))
        t+=self.pt*sum(3**r*((c,3)in items)+2*3**r*((c,5)in items) for r,c in enumerate(self.shelves))
        return (u*16+min(3,h>>1)*4+min(3,v>>1))*self.nt+t
    def header(self):
        return dict(m=self.m,side=self.side,grid=public()[self.m]['map_hash'],si=self.si.tolist(),qi=self.qi.tolist(),nv=self.nv,nt=self.nt,states=self.length,active=self.active,boxes=self.shelves,pt=self.pt)
class Train:
    def __init__(self,board,a):
        self.risk=a
        self.k=k=board;self.n=k.length
        self.mod=mod=gpu.jit('#define SECOND %d\n#define PT %d\n#define NP %d\n#define NT %d\n'%(a.second,k.pt,k.nv,k.nt)+(P/'wharf30.cu').read_text('utf8'))
        self.first,self.hidden,self.collect,self.pack,self.back=[gpu.bind(mod,q)for q in ['first','hidden','collect','pack','backup']]
        self.mm=gpu.Matrix()
        self.prob=gpu.Storage(8*self.n)
        self.moves=gpu.upload(k.move);self.cells=gpu.upload(k.touch);self.pen=gpu.upload(k.pen)
        self.a=gpu.Storage(4*self.n);self.b=gpu.Storage(4*self.n)
        self.out=gpu.Storage(self.n)
    def estimates(self,names,smooth=0.,temperature=1.,late=False,fast=False):
        t=time.perf_counter()
        nets=[[gpu.upload(p)for p in self.k.net(key,l,late)]for l,key in enumerate(names)]
        B=min(196608,self.n)
        storage=[gpu.Storage(n*B*4)for n in (96,96,8,6)]
        l1,l2,z,s=storage
        for i in range(0,self.n,B):
            size=min(B,self.n-i)
            s.zero()
            for j,(us,q,c,A,a,D,d)in enumerate(nets):
                self.first(size*24,us,q,c,l1,i,size)
                self.mm.product(l1,A,l2,size,96,96,fast)
                self.hidden(size*96,l2,a,size)
                self.mm.product(l2,D,z,size,8,96,False)
                self.collect(size,z,d,s,size,float(1/temperature),float(1/len(names)))
            self.pack(size,s,self.prob.offset(i*8),size,float(smooth))
            if i%(16*B)==0:gpu.sync()
        gpu.sync()
        for v in storage+sum(nets,[]):v.close()
        print('estimates',len(names),'late',late,'sec',round(time.perf_counter()-t,2),flush=True)
    def step(self,save=False,discount=.997,toss=.074,safe=.0001,tie=.0001):
        self.back(self.n,self.a,self.b,self.moves,self.cells,self.pen,self.prob,self.out if save else gpu.P(),self.n,float(discount),float(toss),float(safe),float(tie),self.risk.jam,self.risk.risk,self.risk.wait,self.risk.block)
        self.a,self.b=self.b,self.a
    def close(self):
        for obj in (self.moves,self.cells,self.pen,self.prob,self.a,self.b,self.out):obj.close()
        self.mm.close();gpu.close(self.mod)
def generate(a):
    budget(a.guard)
    assert a.m==2 and a.side in (0,1)
    board=Map(a.m,a.mode,[7,12,17],a.active,a.side)
    names=roster(a.m,a.group)
    path=DEST/a.tag
    path.mkdir(exist_ok=True,parents=True)
    assert not (path/'model.json').exists()
    ctx=gpu.init()
    assert board.length*len(a.layers)<2147483648
    assert gpu.memory()[0]>2700+(17*board.length>>20)
    start=time.perf_counter()
    print(a.tag,'states',board.length,'peers',len(names),'gpu',gpu.memory(),flush=True)
    trainer=Train(board,a)
    epochs=sorted(set(a.layers))
    hashes={};history=[]
    data=dict(config=vars(a),board=board.header(),peers={x:sha(locate(a.m,x))for x in names},layers=hashes,
        code=memo([P/'wharf30.cu',P/'cuda30.py',P/'wharffit30.py',P/'oartrain30.py',OLDB/'train27.py']),log=history)
    trainer.a.zero()
    trainer.estimates(names,a.smooth,a.temp,a.late,a.fast)
    out=np.empty(board.length,'u1')
    buf=np.empty(min(board.length,2000000),'f')
    for tick in range(1,max(epochs)+1):
        if tick==40 and a.late:trainer.estimates(names,a.smooth,a.temp,False,a.fast)
        trainer.step(tick in epochs,a.gamma,a.drop,a.safe,a.tie)
        if tick%20==0:gpu.sync()
        if tick in epochs:
            trainer.out.get(out)
            trainer.a.get(buf)
            assert np.isfinite(buf).all()and np.max(buf)<tick+2
            value=round(float(np.mean(buf[22::board.nt],dtype='f8')),5)
            dest=path/f'a{tick}.z'
            dest.write_bytes(zlib.compress(out,1))
            hashes[str(tick)]=sha(dest)
            sec=round(time.perf_counter()-start,2)
            history.append([tick,sec,value,round(float(np.max(buf)),5)])
            print(a.tag,tick,sec,'mean',value,'bytes',dest.stat().st_size,flush=True)
            save(path/'state.json',data)
    trainer.close()
    save(path/'model.json',data)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('m',type=int);p.add_argument('tag')
    p.add_argument('--group',default='pure');p.add_argument('--mode',type=int,default=1)
    p.add_argument('--layers',nargs='+',type=int,default=[16,26,39,52,67,88,119,171,243])
    for n,v in dict(jam=.014,risk=.045,wait=.08,block=.006,guard=3250,drop=-1.,gamma=.997,safe=.00007,tie=.00005,smooth=.0015,temp=1.).items():
        p.add_argument('--'+n,type=type(v),default=v)
    p.add_argument('--side',required=True,type=int);p.add_argument('--second',type=int,default=1)
    p.add_argument('--boxes',nargs='*',type=int,default=[]);p.add_argument('--active',nargs='+',type=int)
    p.add_argument('--late',action='store_true');p.add_argument('--fast',action='store_true')
    generate(p.parse_args())
