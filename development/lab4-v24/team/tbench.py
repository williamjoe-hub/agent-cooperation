from kit24 import *
from time24 import *
import argparse,gc
def test(f,i,a):
    q=prev(f,i%6 if i<6 else i-6,i<6)
    k=kitchen(initial(q['layout'],0))
    samples=q['sample']
    # Development-only route seeds to estimate best reachable sensitivity.
    starts=None
    if a.seed==1:
        starts=[]
        for z,p,opt in samples:
            starts.extend([s for t,s,u,d,w in replay(k,z,p) if t==0 or 5 in p[t-1]])
    model=Clock(k)
    t=time.perf_counter()
    idx,adj=model.graph(a.cap,a.bias,starts)
    g=time.perf_counter()
    table=(idx,*model.solve(idx,adj))
    m=time.perf_counter()
    scores=[]
    for z,p,opt in samples:
        v=connect(model,table,z,p,375,opt,a.connect)
        scores.append(realized(k,z,v,375,opt))
    v=time.perf_counter()
    print(f,i,round(model.eta,1),len(idx),sum(map(len,table[1])),len(table[2])-1,'gold',round(sum(q['new'])/len(scores),3),'delta',sum(scores)-sum(q['new']),'time',*[round(x,3) for x in (g-t,m-g,v-m)],flush=True)
    return scores
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--families',nargs='+',default=['multiroom','ring','bottleneck','open'])
    parser.add_argument('--idx',type=int,nargs='+',default=range(6))
    parser.add_argument('--cap',type=int,default=18000)
    parser.add_argument('--connect',type=int,default=190)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--bias',type=float,default=.98)
    a=parser.parse_args()
    import team
    for f in a.families:
        for i in a.idx:
            test(f,i,a)
            for fn in (team._segment,team._route,team._follow):fn.cache_clear()
            gc.collect()

