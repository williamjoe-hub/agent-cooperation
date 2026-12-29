from kit24 import *
from cycle24 import *
import argparse
f=sys.argv[1];i=int(sys.argv[2]);cap=int(sys.argv[3]);bias=float(sys.argv[4])
q=prev(f,i%6 if i<6 else i-6,i<6)
k=kitchen(initial(q['layout'],0));m=Model(k)
samples=q['sample'];starts=None
if '--seed' in sys.argv:
    starts=[]
    for z,p,opt in samples:
        starts.extend([s for t,s,u,d,w in replay(k,z,p)if t==0 or 5 in p[t-1]])
idx,adj=m.graph(cap,bias,starts)
e,T,P=m.solve(idx,adj)
print(len(idx),len(e),len(T)-1)
print('control',q['new'])
for z,p,opt in samples:
    n=0;hits=0;best=(0,-999);wanted=realized(k,z,p,375,opt)+1
    bestextra=999
    for t,u,v,d,act in replay(k,z,p):
        s=m.sig(u)
        if s in idx and (not t or 5 in p[t-1]):
            hits+=1
            j=idx[s]
            x=int(np.searchsorted(T[:,j],375-t,side='right')-1)
            best=max(best,(n+x,-int(T[x,j])-t))
            if wanted-n<len(T):bestextra=min(bestextra,t+int(T[wanted-n,j])-375)
        n+=d
    print('orders planned',n,'len',len(p),'hits',hits,'via',best,'extra t',bestextra)
