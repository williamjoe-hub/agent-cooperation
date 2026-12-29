from timeprobe import *
from mapf24 import *
import gc
def reach_early(m,table,z,h=400):
    idx,E,T=table
    t0=None
    slots=[]
    for w,d,p in m.choices(z):
        j=idx.get(m.sig(w))
        if j is None:continue
        x,y=w[4]
        for q in range(len(T)-1,0,-1):
            dist=eta(T[q],j,x,y)
            if dist+len(p)<=h:
                slots.append((q+d,-dist-len(p),j,x,y,q,p))
                break
    if not slots:return 0,0,()
    n,t,j,x,y,q,p=max(slots)
    path=p+emit(E,T,j,x,y,q)
    result=sum(r[3]for r in replay(m.k,z,path))
    assert result==n,(n,result)
    return n,t,path
def early(f,i,maker=Dancer,cap=18000,bias=1.2,mode=0):
    q=prev(f,i%6 if i<6 else i-6,i<6)
    k=kitchen(initial(q['layout'],0))
    t=time.perf_counter();m=maker(k,mode)
    idx,adj=m.graph(cap,bias);g=time.perf_counter()
    table=(idx,*m.solve(idx,adj));h=time.perf_counter()
    vals=[]
    for j,base in enumerate(q['new']):
        o=initial(q['layout'],q['origin']+j)
        if j%2:o['players'].reverse()
        z=encode(k,o);n,steps,p=reach_early(m,table,z)
        vals.append(n-base)
    print(f,i,len(idx),len(table[2])-1,vals,'time',*[round(x,2)for x in(g-t,h-g,time.perf_counter()-h)],flush=True)
if __name__=='__main__':
    for f in sys.argv[1:]:
        for i in range(6):
            early(f,i)
            gc.collect()
