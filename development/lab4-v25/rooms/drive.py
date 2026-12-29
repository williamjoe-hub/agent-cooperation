"""Development counterpart replay with fixed source models, paired actor streams and exact visible-state transitions."""
from hall import *
from collections import Counter
import importlib,itertools
class Instant:
    def __init__(self,n,k):
        with np.load(weights(n),allow_pickle=False)as f:
            if 'idx'in f:
                a,B,b,C,c=[f[x]for x in 'aBbCc']
                A=np.zeros((63*26,len(a)),dtype='f');A[f['idx']]=f['scale'][:,None]*f['A']
                C,c=C[:,:6].copy(),c[:6]
            else:
                A,a,B,b,C,c=[f[x]for x in ('actor_0.kernel','actor_0.bias','actor_1.kernel','actor_1.bias','policy.kernel','policy.bias')]
        self.k=k
        self.A=A.reshape(63,26,-1);self.B=B;self.b=b;self.C=C;self.c=c
        obj=decode(k,(40,44,1,1,(23,23),()),0)['objects']
        fixed=a.copy()
        for cell,item in enumerate(sum(obj,[])):
            if item in (2,4,6,7,8):fixed+=self.A[cell,{2:11,4:12,6:14,7:15,8:10}[item]]
        self.const=fixed;self.play={};self.pots={};self.items={}
        for i in (0,1):
            for s in k.moves:
                r=self.A[s//4]
                v=r[i]+r[2+i*4+s%4]
                self.play[i,s,1]=v
                self.play[i,s,3]=v+r[23]
                self.play[i,s,5]=v+r[22]
                self.play[i,s,9]=v+r[18]*3+r[21]
        for p in k.pots:
            for t in range(24):
                row=self.A[p];self.pots[p,t]=row[16]*(23-t)if t>=20 else row[18]*3+row[20]*t+row[21]*(not t)
        for x in k.counters:
            r=self.A[x]
            for v in (3,5,9):
                self.items[x,v]=-r[11]+(r[23]if v==3 else r[22]if v==5 else 3*r[18]+r[21])
        self.ends=self.A[:,25].sum(0);self.cache={}
    def probabilities(self,z,t,i):
        key=z[i],z[i^1],z[2+i],z[3-i],z[4],z[5],t>360
        row=self.cache.get(key)
        if row is None:
            h=self.const+self.play[0,z[i],z[2+i]]+self.play[1,z[i^1],z[3-i]]+self.pots[6,z[4][0]]+self.pots[32,z[4][1]]
            for pair in z[5]:h+=self.items[pair]
            if t>360:h+=self.ends
            y=np.tanh(np.tanh(h)@self.B+self.b)@self.C+self.c
            p=np.exp(y-y.max()).astype(float)
            if len(self.cache)>72000:self.cache.clear()
            self.cache[key]=row=tuple(np.cumsum(p/p.sum()).tolist())
        return row
    def act(self,z,t,i,x):
        row=self.probabilities(z,t,i)
        if x<row[2]:
            if x<row[0]:return 0
            if x<row[1]:return 1
            return 2
        if x<row[3]:return 3
        return 4 if x<row[4]else 5
def restore(row,i):
    s,b,h,g,p,it=row[:6]
    return (s,b,h,g,tuple(p),tuple(map(tuple,it))) if i==0 else (b,s,g,h,tuple(p),tuple(map(tuple,it)))
def source(n,tag='foundation',mode='base'):
    f=D/tag/(n+'-'+mode+'.json')
    data=read(f);trace=unpack(f.with_suffix('.gz'))
    assert data['roles']==[0,1]
    return data,trace
def compare(names,tag='foundation'):
    k=kitchen(initial(MAP,6))
    a=b=0
    for n in names:
        model=Instant(n,k);out,traces=source(n,tag)
        seeds=out['seeds']
        count=0
        for ix,tr in enumerate(traces):
            i,j=divmod(ix,len(seeds))
            nums=np.random.default_rng(seeds[j]+2-i).random(400).tolist()
            for t,line in enumerate(tr):
                z=restore(line,i)
                pred=model.act(z,t,1-i,nums[t]);a+=1
                if pred!=line[7]:b+=1;count+=1
        print('match',n,400*len(traces)-count,400*len(traces),flush=True)
    print('steps',a,'errors',b,flush=True)
def turn(k,z,i,u,v):
    return step(k,z,*((v,u)if i else(u,v)))
def play(k,model,planner,i,seed,j,tr=None,start=0,record=False):
    # Replay the nominal policy until the selected decision point.
    at=0;last=4;orders=0
    if tr is None:
        o=initial(MAP,seed)
        if j%2:o['players'].reverse()
        z=encode(k,o)
    else:
        while at<start:
            line=tr[at];z=restore(line,i)
            if line[9]is not None:planner.watch(k,z,i,last)
            last=line[6];orders+=line[8];at+=1
        if at>=400:return orders,tr if record else None
        z=restore(tr[at],i)
    rnd=np.random.default_rng(seed+2-i).random(400).tolist()
    rows=[]if not record or tr is None else tr[:at]
    for t in range(at,400):
        planner.watch(k,z,i,last)
        u=planner.act(k,z,i,400-t)
        if u is None:u=4
        assert 0<=u<=5,(t,z,u)
        v=model.act(z,t,1-i,rnd[t])
        y,n=turn(k,z,i,u,v)
        if record:rows.append((z[i],z[1-i],z[2+i],z[3-i],z[4],z[5],u,v,n,None,getattr(planner,'goal',None)))
        last=u;z=y;orders+=n
    return orders,rows
def select(label,tr,kind):
    if str(label).isdigit():return int(label)
    if label=='aware':
        test=kind.Decision()
        for t,line in enumerate(tr):
            if line[9]is not None and test.open(line,t):return t
        return 400
    if label=='late':
        for t,line in enumerate(tr):
            r=line[9]
            if r and (r[2]>=62 or r[7]>=39):return t
        return 400
    raise ValueError(label)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('tag');ap.add_argument('--script',default='machine')
    ap.add_argument('--names',nargs='+',default=['mosaic'])
    ap.add_argument('--modes',nargs='+',type=int,default=[0])
    ap.add_argument('--source',default='foundation')
    ap.add_argument('--start',default='21');ap.add_argument('--seed',type=int,default=6472957)
    ap.add_argument('--n',type=int,default=8);ap.add_argument('--stride',type=int,default=37397)
    ap.add_argument('--trace',action='store_true');ap.add_argument('--check',action='store_true')
    ap.add_argument('--force',action='store_true')
    c=ap.parse_args()
    names=[n for group in c.names for n in SETS.get(group,[group])]
    if c.check:return compare(names,c.source)
    k=kitchen(initial(MAP,6))
    script=importlib.import_module(c.script)
    all_scores=[]
    for name in names:
        now=time.monotonic()
        if (D/'PAUSE').exists():return
        model=Instant(name,k)
        raw=c.start=='0'
        if not raw:data,traces=source(name,c.source)
        if raw:seeds=[c.seed+c.stride*j for j in range(c.n)]
        else:seeds=data['seeds'][:c.n]
        if not raw:assert len(seeds)==c.n
        before=[0]*2*c.n
        if not raw:before=[data['orders'][i*len(data['seeds'])+j] for i in(0,1)for j in range(c.n)]
        scores=[before]
        for mode in c.modes:
            stamp=sha(D/(c.script+'.py'))
            f=D/c.tag/(name+'-'+c.script+'_'+str(mode)+'.json')
            if f.exists()and not c.force:
                old=read(f)
                assert old['version']==stamp and old['seeds']==seeds and old['start']==c.start
                if c.trace:assert f.with_suffix('.gz').exists()
                scores.append(old['orders']);continue
            vals=[];histories=[];cuts=[]
            for i in (0,1):
                for j,seed in enumerate(seeds):
                    tr=traces[i*len(data['seeds'])+j]if not raw else None
                    if c.start=='auto':
                        cut,setup=script.policy(k,tr,mode)
                    else:
                        cut=select(c.start,tr,script);setup=mode
                    planner=script.Planner(setup)
                    v,h=play(k,model,planner,i,seed,j,tr,cut,c.trace)
                    vals.append(v);cuts.append(cut)
                    if c.trace:histories.append(h)
            if c.trace:pack(f.with_suffix('.gz'),histories)
            save(f,dict(version=stamp,seeds=seeds,roles=[0,1],start=c.start,orders=vals,cuts=cuts))
            scores.append(vals)
        x=np.asarray(scores)
        all_scores.append(x)
        print(name,x.sum(1).tolist(),(x==0).sum(1).tolist(),round(time.monotonic()-now,1),mem(),flush=True)
    x=np.hstack(all_scores)
    print('class',c.script,'modes',['base',*c.modes])
    for idx,m in enumerate(['base',*c.modes]):
        y=x[idx]-x[0]
        offsets=np.asarray([z[idx].sum()-z[0].sum()for z in all_scores])
        print(m,x[idx].sum(),round(float(x[idx].mean()),4),int((x[idx]==0).sum()),int((y>0).sum()),int((y<0).sum()),offsets.tolist())
if __name__=='__main__':main()

