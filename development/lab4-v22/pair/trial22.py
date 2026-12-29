from improve22 import *
from itertools import product,permutations
T=token(c,z)
def solve(T,ids,threshold,time=20):
    found=[]; start=time_module.perf_counter()
    for u in product((12,21,30),repeat=len(ids)):
        new=list(T)
        for j,x in zip(ids,u):
            i,s,p,h=new[j]
            new[j]=(i,x,p+4*(x-s),h)
        q=emit(new)
        if len(q)>threshold:continue
        r={}
        for i,s,p,h in new:
            if s in (12,21,30):
                x=r.get(s,0)+ (1 if p%4==2 else -1)
                if x<0 or x>1:break
                r[s]=x
        else:
            if valid(q,new):
                print(len(q),u,flush=True)
                found.append((len(q),new,q))
                (D/'win.pkl').write_bytes(pickle.dumps(min(found)))
                threshold=len(q)-1
        if time_module.perf_counter()-start>time:break
    return min(found) if found else None
if __name__=='__main__':
    import time as time_module
    solve(T,[41,45,49,52,55,44,47,61,65],389)
