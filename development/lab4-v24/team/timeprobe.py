from kit24 import *
from time24 import *
def check(m,z,p,h,opt,table,cap):
    k=m.k;idx,edges,T=table
    old=realized(k,z,p,h,opt)
    seen={};front=[]
    besttime=999;bestpath=()
    def add(u,t,n,stamp):
        nonlocal besttime,bestpath
        if seen.get((u,n),999)<=t:return
        seen[u,n]=t
        if t<h-26:front.append((u,t,n,stamp))
        q=idx.get(m.sig(u))
        if q is None:return
        steps=old+1-n
        if steps>=len(T) or steps<=0:return
        x,y=u[4]
        delay=eta(T[steps],q,x,y)
        if t+delay<besttime:
            besttime=t+delay
            bestpath=stamp+emit(edges,T,q,x,y,steps)
    n=0
    for t,u,v,d,act in replay(k,z,p):
        if not t or 5 in p[t-1]:add(u,t,n,p[:t])
        n+=d
    for j,(u,t,n,stamp)in enumerate(front):
        if j>=cap:break
        for w,d,path in m.choices(u):
            add(w,t+len(path),n+d,stamp+path)
    n=sum(q[3] for q in replay(k,z,bestpath))
    return besttime-h,n-old
def go(f,i,maker=Clock,cap=16000,bias=1.36,connect=300,verbose=False):
    q=prev(f,i%6 if i<6 else i-6,i<6)
    k=kitchen(initial(q['layout'],0));m=maker(k)
    t=time.perf_counter();idx,adj=m.graph(cap,bias)
    g=time.perf_counter();table=(idx,*m.solve(idx,adj));h=time.perf_counter()
    res=[check(m,z,p,375,opt,table,connect)for z,p,opt in q['sample']]
    print(f,i,len(idx),len(table[2])-1,[d if s==1 else (d,s)for d,s in res],*[round(v,2)for v in(g-t,h-g,time.perf_counter()-h)],flush=True)
if __name__=='__main__':
    for f in sys.argv[1:]:
        for i in range(6):go(f,i)
