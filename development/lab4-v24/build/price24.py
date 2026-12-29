"""Compute a potential for event planning via dual prices of a relaxed steady kitchen flow."""
from events24 import *
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from robust import journeys
from functools import lru_cache
@lru_cache(64)
def relax(m,cab,f1,f2,noisy=0):
    spec=maps[m];k=kitchen(initial(spec,0))
    shelves=config(m,cab)
    hands=(1,3,5,9)
    variables={}
    events=[]
    def var(x):
        return variables.setdefault(x,len(variables))
    fee=dict(zip(k.pots,(f1,f2)))
    goal=var('score')
    for p in k.pots:var(p)
    for c in shelves:
        for h in hands[1:]:var((c,h))
    positions=tuple(k.onions+k.plates+k.pots+k.goals)+tuple(shelves)
    for pose in sorted(k.moves):
        site=pose//4+(-k.w,k.w,1,-1)[pose%4]
        if site not in positions:continue
        def add(hand,out,feat=(),base=0.):
            var((pose,out,'position'))
            events.append((site,pose,hand,out,feat,base))
        if site in k.pots:
            add(3,1,((var(site),1.),))
            add(5,9,((var(site),-3.),),-fee[site])
        elif site in k.goals:add(9,1,((goal,1.),))
        elif site in k.onions:add(1,3)
        elif site in k.plates:add(1,5)
        elif site in shelves:
            for h in hands[1:]:
                add(1,h,((var((site,h)),-1.),))
                add(h,1,((var((site,h)),1.),))
    rows=[];cols=[];values=[];b=[];names=[]
    def addrow(terms,rhs,name):
        for j,v in terms:rows.append(len(b));cols.append(j);values.append(v)
        b.append(rhs);names.append(name)
    def arcs(s,h):
        d=journeys(k,s,-1)
        for site,p,i,q,feat,base in events:
            if h!=i or site not in d:continue
            cost=next(len(a)for t,a in d[site]if t==p)
            yield (*feat,(var((p,q,'position')),1)),cost-base,p,q,site
    for key,i in list(variables.items()):
        if type(key)!=tuple or len(key)!=3:continue
        s,h,_=key
        for terms,rhs,p,q,site in arcs(s,h):
            addrow((*terms,(i,-1)),rhs,(s,h,p,q,site))
    A=coo_matrix((values,(rows,cols)),shape=(len(b),len(variables))).tocsr()
    bounds=[(None,None)]*len(variables)
    origin=next(i for k1,i in variables.items()if isinstance(k1,tuple)and len(k1)==3)
    bounds[origin]=(0,0)
    c=[0.]*len(bounds);c[0]=-1
    v=linprog(c,A,b,bounds=bounds,method='highs-ds')
    if not v.success:raise ValueError(v.message)
    x=v.x
    flow=[]
    for j,f in enumerate(-v.ineqlin.marginals):
        if f>.0001:flow.append([round(f,3),*names[j]])
    cost={}
    for s in sorted(k.moves):
        for h in hands:
            cost[s,h]=max([sum(x[i]*q for i,q in terms)-l for terms,l,p,g,site in arcs(s,h)]or[-32])
    opt=dict(goal=x[goal],pots=[x[variables[p]]for p in k.pots],fee=[fee[p]for p in k.pots],shelves={c:[x[variables[(c,h)]]for h in hands[1:]]for c in shelves},flow=flow)
    return opt,cost
def prices(m,cab,f1,f2):
    x,cost=relax(m,cab,f1,f2)
    return ' '.join(map(str,[x['goal'],*x['pots'],*x['fee'],*(v for f in x['shelves'].values()for v in f),len(cost),*(v for (p,h),c in cost.items()for v in (p,h,round(c,5)))]))
if __name__=='__main__':
    m=int(sys.argv[1]);cab=0
    for f in (0,2,4,6,8,10,12,16,20,24,30,36,48):
        d,cost=relax(m,cab,0,f)
        d['bound']=round(d['goal']/(2+f/31),3)
        if 'flow' not in sys.argv:d.pop('flow',None)
        print(f,d,flush=True)

