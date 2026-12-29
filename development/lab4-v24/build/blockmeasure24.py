from lab24 import *
from dynamics import initial,decode
from policy_lib import feature_tensor
from core import kitchen
import itertools
k=kitchen(initial(public()[0],34481))
for v,g,f,t,items in [(11,3,3,22,()),(11,1,0,21,()),(12,3,0,0,((3,3),)),(12,3,0,0,()),(1,3,0,0,()),(2,3,0,0,()),(13,3,0,0,())]:
 params=opponent(f'pg24_{v}',0,[42],1).p
 states=[];desc=[]
 for h,a,extra in itertools.product([1,3,5],k.moves,[(),((10,5),),((14,5),),((1,5),),((17,3),),((17,5),)]):
    if a//4==7:continue
    z=(a,7*4+f,h,g,(t,),tuple(sorted(items+extra)))
    states.append(feature_tensor(decode(k,z,124),1).ravel())
    desc.append((h,a//4,a%4,*[c for c,x in extra]))
 A,a,B,b,C,c=params
 p=np.tanh(np.tanh(np.vstack(states)@A+a)@B+b)@C+c
 p=np.exp(p-p.max(axis=1,keepdims=True));p/=p.sum(axis=1,keepdims=True)
 scores=p[:,1:4].copy()
 for l,(_,x,*rest) in enumerate(desc):
    if x in [12,8,6]:scores[l,[12,8,6].index(x)]=0
 value=scores.sum(1)
 def info(idx):
    i=max(idx,key=value.__getitem__)
    return round(float(value[i]),4),desc[i],int(np.argmax(scores[i]))+1
 print('peer',v,g,f,t,items,'max',info(range(len(desc))),'no extra',*[info([l for l,q in enumerate(desc)if len(q)==3 and q[0]==x]) for x in (1,3,5)])

