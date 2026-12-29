"""Development-only movement diagnostics. Bypass classification when isolating routing."""
from observe import *
sys.path[:0]=[str(D),str(R/'candidates/delta/src')]
from dynamics import step,encode,decode,initial
from core import kitchen
import brigade24, warden

class Quick:
    def __init__(self,actor,k):
        A,a,B,b,C,c=actor.p;self.rng=actor.rng
        self.k=k;self.role=actor.role
        self.A=A.reshape(63,26,-1);self.B=B;self.b=b;self.C=C;self.c=c
        obj=decode(k,(40,48,1,1,(23,23),()),0)['objects']
        fixed=a.copy()
        for cell,item in enumerate(sum(obj,[])):
            if item in (2,4,6,7,8):fixed+=self.A[cell,{2:11,4:12,6:14,7:15,8:10}[item]]
        self.const=fixed
        self.play={}
        for i in (0,1):
            for s in k.moves:
                r=self.A[s//4]
                v=r[i]+r[2+i*4+s%4]
                self.play[i,s,1]=v
                self.play[i,s,3]=v+r[23]
                self.play[i,s,5]=v+r[22]
                self.play[i,s,9]=v+r[18]*3+r[21]
        self.pots={}
        for p in k.pots:
            for t in range(24):
                row=self.A[p];self.pots[p,t]=row[16]*(23-t)if t>=20 else row[18]*3+row[20]*t+row[21]*(not t)
        self.ends=self.A[:,25].sum(0)
        self.cache={}
    def act(self,z,t,j):
        key=(z,t>360)
        row=self.cache.get(key)
        if row is None:
            i=self.role
            h=self.const+self.play[0,z[i],z[2+i]]+self.play[1,z[i^1],z[3-i]]+self.pots[6,z[4][0]]+self.pots[32,z[4][1]]
            for cell,v in z[5]:
                r=self.A[cell]
                h+=-r[11]+(r[23]if v==3 else r[22]if v==5 else 3*r[18]+r[21])
            if t>360:h+=self.ends
            y=np.tanh(np.tanh(h)@self.B+self.b)@self.C+self.c
            p=np.exp(y-y.max()).astype(float)
            self.cache[key]=row=np.cumsum(p/p.sum()).tolist()
        x=self.rng[j].random()
        for b,y in enumerate(row):
            if x<y:return b
        return 5

def one(k,cm,c,actor,name,mode,idx):
    import importlib
    module=importlib.import_module(c.script)
    i=1-actor.role;records=[];epochs=[]
    tic=time.perf_counter()
    for j,seed in enumerate(c.seeds):
        o=initial(cm,seed)
        if j%2:o['players'].reverse()
        z=encode(k,o)
        guard=module.Guard();orig=brigade24.Run();last=4;sales=0;trace=[]
        stat=[0]*16
        for t in range(400):
            guard.watch(k,z,i,last)
            orig.watch(k,z,i,last)
            if mode==0:u=orig.cycle(k,z,i,400-t)
            else:u=guard.plan(k,z,i,400-t,mode)
            if u is None:
                u=guard.plan(k,z,i,400-t,1)
                if u is None:u=4
            v=actor.act(z,t,j)
            nxt,n=step(k,z,*((v,u)if i else(u,v)))
            sales+=n
            if c.trace:trace.append([z[i],z[1-i],z[2+i],z[3-i],z[4],z[5],u,v,n,guard.plans[2] if guard.plans else None,[],[]])
            for a in range(2):
                r=i^a;pose=z[r];cell=brigade24.face(pose)
                if z[r+2]!=nxt[r+2]:
                    if cell==9:stat[7*a]+=1
                    if cell in k.pots and z[r+2]==3:stat[7*a+1]+=1
                    if cell in k.counters and z[r+2]==3:stat[7*a+2]+=1
                    if cell in k.counters and nxt[r+2]==3:stat[7*a+3]+=1
                    if cell==17:stat[7*a+4]+=1
                    if nxt[r+2]==5:stat[7*a+5]+=1
                if pose//4==nxt[r]//4:stat[7*a+6]+=1
            stat[14]+=int(k.moves[z[i]][u]//4!=nxt[i]//4)
            stat[15]+=int(u==4)
            z=nxt;last=u
        records.append((sales,stat))
        if c.trace:epochs.append(trace)
    if c.trace:
        file=D/c.tag/(name+'-'+c.script+'_'+str(mode)+f'.t{i}.json')
        file.parent.mkdir(parents=True,exist_ok=True);file.write_text(json.dumps(epochs))
    return records

def main():
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--script',default='warden')
    p.add_argument('--modes',nargs='+',type=int,default=[0,1,3,6])
    p.add_argument('--names',nargs='+',default=list(WARM))
    p.add_argument('--seed',type=int,default=15431931);p.add_argument('--stride',type=int,default=7549)
    p.add_argument('--n',type=int,default=6);p.add_argument('--trace',action='store_true')
    c=p.parse_args()
    if c.names==['mosaic']:c.names=MOSAIC
    if c.names==['oyster']:c.names=OYSTER
    assert set(c.names)<=set(PG+WARM+MOSAIC+OYSTER)
    c.seeds=[c.seed+j*c.stride for j in range(c.n)]
    cm=public()[9];k=kitchen(initial(cm,2));totals=[]
    for name in c.names:
        tic=time.perf_counter();out=[]
        cache=({}, {})
        for mode in c.modes:
            rows=[]
            for i in (0,1):
                a=Fixed(name,[s+2-i for s in c.seeds],1-i)
                actor=Quick(a,k);actor.cache=cache[i]
                rows+=one(k,cm,c,actor,name,mode,i)
            f=D/c.tag/(name+'-'+c.script+'_'+str(mode)+'.json')
            item=dict(orders=[r[0]for r in rows],stats=[r[1]for r in rows],seeds=c.seeds)
            save(f,item)
            out.append(item['orders'])
        x=np.array(out)
        print(name,x.sum(1).tolist(),(x==0).sum(1).tolist(),round(time.perf_counter()-tic,1),flush=True)
        totals.append(x)
    x=np.hstack(totals)
    print(c.modes,x.shape,x.sum(1),x.mean(1).round(4),(x==0).sum(1), 'wins',(x>x[0]).sum(1),'loss',(x<x[0]).sum(1),flush=True)
if __name__=='__main__':main()
