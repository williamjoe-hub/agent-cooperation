"""Station-level LP relaxation. Fractional long-run work and reduced cost estimates."""
from setup26 import *
from collections import defaultdict,deque
from scipy.optimize import linprog,OptimizeWarning
from scipy.sparse import coo_matrix
from warnings import filterwarnings
filterwarnings('ignore',category=OptimizeWarning)
def solve(k,shelves=None,clock=22,verbose=0):
    if shelves is None:shelves=k.counters
    q=lambda c:f'{c%k.w}{c//k.w}'
    events=[]
    # State after an interaction is pose, hand. 
    for n,s in enumerate((k.onions,k.plates,k.goals,k.pots,shelves)):
        for c in s:
            for x,d in k.dist[c].items():
                if d!=1:continue
                def add(src,dst,symbol,stock=None,v=1):
                    events.append((x,src,dst,c,symbol,stock,v))
                if n==0:add(0,1,'+o')
                elif n==1:add(0,2,'+b')
                elif n==2:add(3,0,'X','serve')
                elif n==3:
                    add(1,0,'oP',('P',c))
                    add(2,3,'bP',('P',c),-3)
                else:
                    for h in (1,2,3):
                        add(h,0,'W'+'obs'[h-1],('W',c,h))
                        add(0,h,'obs'[h-1]+'W',('W',c,h),-1)
    positions=sorted({x for x,*_ in events})
    distances={}
    for x in positions:
        wave=deque([x]);seen={x:0}
        while wave:
            y=wave.popleft()
            for v in k.moves[y]:
                if v in seen:continue
                seen[v]=seen[y]+1;wave.append(v)
        distances[x]={y:d+1 for y,d in seen.items()}
    labels={x:min(distances[x])for x in positions}
    components=sorted(set(labels.values()))
    workers={c:1 for c in components}
    if len(components)==1:workers[components[0]]=2
    assert sum(workers.values())==2
    tasks={};rows=defaultdict(list)
    def eq(i,k,v): rows[k].append((i,v))
    E=[]
    # Link poses holding the same object type via legal short walks.
    for u in sorted(set((x,a)for x,_,a,*_ in events)):
        x,hand=u
        for y,pre,after,c,symbol,stock,v in events:
            if pre!=hand or y not in distances[x]:continue
            e=len(E);d=distances[x][y]
            E.append((x,hand,y,after,c,symbol,d,stock))
            eq(e,('flow',x,hand),1)
            eq(e,('flow',y,after),-1)
            if stock is not None:eq(e,stock,v)
            eq(e,('work',labels[x]),d)
            if symbol=='bP':eq(e,('cook',c),clock)
    T=len(E);N=T+1
    for c,n in workers.items():eq(T,('work',c),-n)
    for c in k.pots:eq(T,('cook',c),-1)
    def matrix(keys):
        ii=[];jj=[];vv=[];b=[]
        for i,key in enumerate(keys):
            for j,v in rows[key]:
                ii.append(i);jj.append(j);vv.append(v)
            b.append(int(key=='serve'))
        return coo_matrix((vv,(ii,jj)),shape=(len(keys),N)).tocsr(),b
    equal=[k for k in rows if k[0] not in ('work','cook')]
    upper=[k for k in rows if k[0] in ('work','cook')]
    costs=np.zeros(N);costs[T]=1
    sol=linprog(costs,*matrix(upper),*matrix(equal),method='highs',options={'threads':1})
    assert sol.success,sol.message
    reduced=sol.lower.marginals[:-1]
    dual=dict(zip(equal+upper,list(sol.eqlin.marginals)+list(sol.ineqlin.marginals)))
    val=sol.fun
    if verbose:
        print('period',round(val,4),'rate',round(400/val,4),'components',workers,'work dual',[(k,round(float(dual[k]),2))for k in upper])
        for i,z in enumerate(sol.x[:-1]):
            if z<1e-7:continue
            x,a,y,b,c,sym,d,stock=E[i]
            print(f'{z:5.2f}',q(x//4)+'-obs'[a],q(y//4)+sym+q(c),d)
    if verbose>=2:
        for c in shelves:
            print('shelf',q(c),[round(float(dual[('W',c,h)]),2)for h in range(1,4)])
        for c in k.pots:print('pot',q(c),round(float(dual[('P',c)]),2))
        for h in range(4):
            print('flow',h,' '.join(f'{q(x//4)}.{x%4}={dual["flow",x,h]:.1f}'for x in positions if ('flow',x,h) in dual))
    return val,E,reduced,dual
if __name__=='__main__':
    for i in sys.argv[1:]:
        power()
        k,_=public(int(i));print('m',i)
        solve(k,verbose=1)


