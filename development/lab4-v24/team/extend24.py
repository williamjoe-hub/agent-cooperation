from phasebench import *
from collections import defaultdict
def extras(model,idx,adj,mode=1):
    k=model.k
    C=model.C
    attrs=defaultdict(list);paths=defaultdict(dict)
    for q,edge in zip(idx,adj):
        tag=q[0]//4,q[1]//4
        attrs[tag+q[2:]].append((q,edge[:]))
        if mode&4:
            table=paths[tag]
            for u,n,p in edge:
                w=(u[0],u[1],p[-1][0]==5,p[-1][1]==5,p[0][0]==5,p[0][1]==5)
                if w not in table or len(p)<len(table[w][0]):
                    table[w]=p,q[0],q[1]
    moves={}
    for q,edge in zip(idx,adj):
        s,t,h,g,ts,items=q
        if mode&32 and items:continue
        group=attrs[(s//4,t//4)+q[2:]]
        new={}
        for u,n,p in edge:
            if u not in new or len(new[u][1])>len(p):new[u]=(n,p)
        if mode&1:
            for u,others in group:
                if u==q:continue
                for v,n,p in others:
                    if s!=u[0]and p[0][0]==5 or t!=u[1]and p[0][1]==5:continue
                    if v not in new or len(new[v][1])>len(p):new[v]=(n,p)
        if mode&2:
            a = moves.get((s,t))
            if a is None:
                least={}
                for r,x in enumerate(k.moves[s][:5]):
                    for j,y in enumerate(k.moves[t][:5]):
                        if x//4==y//4 or (x//4==t//4 and y//4==s//4):continue
                        m=C[x],C[y]
                        if m==(s,t)or m in least:continue
                        least[m]=((r,j),)
                a=moves[s,t]=list(least.items())
            for x,p in a:
                key=x+q[2:]
                if key in idx:new[key]=(0,p)
        if mode&4:
            for (a,b,h0,h1,u0,u1),(p,l,r)in paths[s//4,t//4].items():
                if u0 and l!=s or u1 and r!=t:continue
                z,n=step(k,(a,b,h,g,ts,items),5 if h0 else 4,5 if h1 else 4)
                if z[2:4]==(h,g):continue
                v=pstate(z)
                if v in idx and (v not in new or len(new[v][1])>len(p)):new[v]=(n,p)
        edge[:]=[(v,n,p)for v,(n,p)in new.items()]
def run(f,i,mode=7,cap=180,full=True):
    q=prev(f,i%6 if i<6 else i-6,i<6)
    k=kitchen(initial(q['layout'],0));m=Clock(k)
    t=time.perf_counter()
    idx,adj=expand(m,load(f,i),full)
    original=sum(map(len,adj))
    extras(m,idx,adj,mode)
    g=time.perf_counter();table=(idx,*m.solve(idx,adj));h=time.perf_counter()
    res=[check(m,z,p,375,opt,table,cap)for z,p,opt in q['sample']]
    print(f,i,len(idx),original,sum(map(len,adj)),[d if s==1 else (d,s)for d,s in res],*[round(v,2)for v in(g-t,h-g,time.perf_counter()-h)],memory()[0],flush=True)
if __name__=='__main__':
    for f in sys.argv[1:]:
        for i in range(6):
            run(f,i)
            gc.collect()
