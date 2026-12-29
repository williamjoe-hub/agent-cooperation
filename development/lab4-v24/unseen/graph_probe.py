from bench import *
from tide24 import expand,layout,merit
from cross import predict
from collections import deque
def first(j,i=0,v=0):
    p=read(trial(j,RULES[j%3],2,'team'))
    tr=p['traces'][v+i*2]
    k=core.kitchen(initial(p['m'],0))
    t=next(t for t,x in enumerate(tr)if not x[9])+10
    return k,tr[t][:6],400-t,p['scores'][2*i+v]
def graph(k,i,z,m,limit,safe):
    ids={z:0}
    nodes=[z];edges=[];row=[];dep=[0]
    for n,s in enumerate(nodes):
        row.append(len(edges))
        for child,r,a,d in expand(k,i,s,m,1):
            if len(child[5])>safe:continue
            nxt=ids.get(child)
            if nxt is None:
                if len(nodes)>=limit:continue
                nxt=len(nodes);nodes.append(child);ids[child]=nxt;dep.append(dep[n]+1)
            edges.append((n,nxt,r,len(a)))
        if len(edges)==row[-1]:edges.append((n,n,0,1000))
    src,dst,r,L=np.asarray(edges,dtype='i').T
    row=np.asarray(row,dtype='i')
    serve=r>0;double=r>1;target=dst[serve];nd=double[serve]
    T=[np.zeros(len(nodes),dtype='i')]
    for n in range(1,28):
        eta=np.full(len(nodes),3000,dtype='i')
        done=T[n-1][target]
        if n>1:done[nd]=T[n-2][target[nd]]
        for _ in range(32):
            nxt=eta[dst]
            nxt[serve]=done
            nxt+=L
            alt=np.minimum.reduceat(nxt,row)
            if not (alt<eta).any():break
            eta=np.minimum(eta,alt)
        if eta.min()>400:break
        T.append(eta)
    return len(nodes),len(edges),max(dep),[int(u[0])for u in T],len(T)
if __name__=='__main__':
    for j in range(*map(int,sys.argv[1].split(':'))):
        for lim in map(int,sys.argv[2].split(',')):
            for stock in map(int,sys.argv[3].split(',')):
                k,z,h,base=first(j)
                t=time.perf_counter()
                a,b,d,eta,x=graph(k,0,z,j%3,lim,stock)
                print(j,FAMS[j%4],stock,lim,a,b,d,'baseline',base,'eta',sum(u<=h for u in eta)-1,'maxn',x,'cost',round(time.perf_counter()-t,3),mem()[-1],'timing',eta[:20],flush=True)
                if mem()[-1]>300:purge()
        purge()
