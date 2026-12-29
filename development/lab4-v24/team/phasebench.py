from timeprobe import *
from collect24 import memory
from operator import itemgetter
import gc
def load(f,i):
    s=(D/'graphs'/f'{f}-{i}.bin').read_bytes()
    return pickle.loads(zlib.decompress(s))
def flip(z):return z[1],z[0],z[3],z[2],z[4],z[5]
lut=[divmod(i,6)for i in range(36)]
rev=[(y,x)for x,y in lut]
def expand(model,bundle,replay=False):
    nodes,links=bundle
    k=model.k
    idx={};adj=[]
    routes=[[],[]]
    for q,edges in zip(nodes,links):
        for f in [False,True]:
            z=flip(q)if f else q
            idx[z]=len(idx);row=[];adj.append(row)
            for (j,d),(n,path) in edges.items():
                target=nodes[j];dst=flip(target)if f!=d else target
                acts=tuple(map((rev if f else lut).__getitem__,path))
                if replay or len(path)>=2 and 35 in path:
                    u=z;m=0
                    for a,b in acts:
                        u,t=step(k,u,a,b);m+=t
                    if m!=n:continue
                    if model.sig(u)!=dst:
                        for nextact in ((5,4),(4,5),(5,5)):
                            v,t=step(k,u,*nextact)
                            if not t and model.sig(v)==dst:
                                acts+=nextact,
                                break
                        else:continue
                row.append((dst,n,acts))
    return idx,adj
def go2(f,i,cap=120,variant=0,full=False):
    q=prev(f,i%6 if i<6 else i-6,i<6)
    k=kitchen(initial(q['layout'],0));m=Clock(k,variant)
    t=time.perf_counter()
    idx,adj=expand(m,load(f,i),full);g=time.perf_counter()
    table=(idx,*m.solve(idx,adj));h=time.perf_counter()
    res=[check(m,z,p,375,opt,table,cap)for z,p,opt in q['sample']]
    print(f,i,len(idx),len(table[2])-1,[d if s==1 else (d,s)for d,s in res],*[round(v,2)for v in(g-t,h-g,time.perf_counter()-h)],memory()[0],flush=True)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('families',nargs='+');parser.add_argument('--idx',type=int,nargs='+',default=range(6))
    parser.add_argument('--cap',type=int,default=130)
    parser.add_argument('--full',action='store_true')
    a=parser.parse_args()
    for family in a.families:
        for i in a.idx:
            go2(family,i,a.cap,0,a.full)
            import team
            for fn in (team._segment,team._route,team._follow):fn.cache_clear()
            gc.collect()
