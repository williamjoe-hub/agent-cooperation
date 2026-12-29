from lab24 import *
from fitbayes24 import setup
from dynamics import initial,encode,step
from core import kitchen
from evidence24 import distributions
from collections import defaultdict
def report(m,peer,cell,face,h,ts):
 k=kitchen(initial(public()[m],0))
 weights=setup(m,[peer])
 q=cell*4+face
 sm=[v for v in range(4)if k.moves[q][v]//4!=cell]
 print(m,peer,q,ts,sm)
 shelf=[f for f in k.counters if f-1 in k.floor or f+1 in k.floor or f+k.w in k.floor or f-k.w in k.floor]
 for item in (1,3,5):
    res=[]
    for it in [()]+[((c,x),)for c in shelf for x in (3,5)]:
       for b in k.moves:
           if b//4==cell:continue
           if b%4 not in (0,2):continue
           z=b,q,item,h,ts,it
           val=distributions(k,z,1,64,weights)[0]
           res.append((round(float(val[sm].sum()),6),it,b//4,b%4))
    base=[x for x in res if not x[1]]
    print(item,min(base)[0],max(base),max(res))
if __name__=='__main__':
 for arg in [(0,'pg24_11',7,3,3,(23,)),(0,'pg24_11',7,0,3,(21,)),(1,'pg24_11',8,0,5,(23,23)),(7,'pg24_14',19,3,9,(21,22))]:report(*arg)
