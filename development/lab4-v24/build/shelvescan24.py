"""Counterfactual placement test. Only training simulators and locally trained policies."""
from lab24 import *
from core import kitchen
from dynamics import initial,decode
from policy_lib import feature_tensor
import itertools
def check(m,name,q,g,ts):
    k=kitchen(initial(public()[m],88))
    agent=opponent(name,m,[53],1)
    w=agent.p
    permitted=[j for j in range(4)if k.moves[q][j]//4!=q//4]
    o=[s for s in k.moves if s//4!=q//4]
    cs=sorted(t for t in k.counters if any(v//4+(-k.w,k.w,1,-1)[v%4]==t for v in o))
    base=(o[0],q,1,g,ts,())
    def feat(z):return feature_tensor(decode(k,z,163),1).reshape(-1).astype(np.float32)
    f0=feat(base)@w[0]
    effects={(c,p):feat((*base[:-1],((c,p),)))@w[0]-f0 for c in cs for p in (3,5)}
    poses=[(p,h)for p in o for h in (1,3,5)]
    F=np.stack([feat((p,q,h,g,ts,()))for p,h in poses])@w[0]+w[1]
    mask=np.array([[k.moves[q][a]//4!=p//4 and k.moves[q][a]//4!=q//4 for a in range(6)]for p,h in poses])
    print(m,name,q,g,ts,cs,flush=True)
    for r in range(4):
        v=[]
        subset=[tuple(zip(c,pp))for c in itertools.combinations(cs,r)for pp in itertools.product((3,5),repeat=r)]
        for start in range(0,len(subset),64):
            b=subset[start:start+64]
            delta=np.stack([sum((effects[u]for u in s),start=np.zeros_like(f0))for s in b])
            Y=np.tanh(F[None]+delta[:,None])
            Y=np.tanh(Y@w[2]+w[3])@w[4]+w[5]
            p=np.exp(Y-Y.max(axis=2,keepdims=True));p/=p.sum(axis=2,keepdims=True)
            f=(p*mask).sum(axis=2)
            for s,x in zip(b,f):
                v.append((float(x.max()),float(x.mean()),s,poses[x.argmax()]))
        print(r,len(v),[(round(b,5),round(a,4),c,(d[0]//4,d[0]%4,d[1]))for a,b,c,d in sorted(v,reverse=True)[:3]],flush=True)
if __name__=='__main__':
    for m,f,q,g,t in [(1,16,34,5,(23,22)),(1,16,32,5,(23,23)),(6,17,147,1,(0,0)),(6,17,147,1,(21,22)),(6,17,117,3,(23,23)),(4,13,103,3,(23,23)),(0,11,28,3,(0,))]:
        check(m,'pg24_'+str(f),q,g,t)

