from geometry25 import *
from collections import Counter
def tuplez(z):
    return tuple(z[:4])+(tuple(z[4]),tuple(map(tuple,z[5])))
def outputs(name):
    rows=[]
    for line in (WORK/(name+'.out')).read_text(encoding='ascii').splitlines():
        j,n,target,d,u,*code=line.split()
        assert int(j)==len(rows)
        path=tuple(divmod(ord(c)-48,6)for c in code[0])if code else ()
        rows.append((int(n),int(target),int(d),int(u),path))
    return rows
def verify(name):
    doc=json.loads((WORK/(name+'.json')).read_text())
    m=doc['m'];k,_=public(m)
    rows=outputs(name)
    n=0;fail=[]
    seen=[]
    assert len(rows)==len(doc['queries'])
    for j,(est,goal,d,other,p)in enumerate(rows):
        if not p:continue
        z=tuplez(doc['real'][j]);served=0
        for a,b in p:z,r=step(k,z,a,b);served+=r
        if served!=goal or len(p)!=d:fail.append((j,served,goal,d,len(p)));continue
        if d<=doc['queries'][j][-2]:n+=1
        seen.append(d-doc['queries'][j][-2]+400)
    print(name,'success',n,'of',len(rows),'best',min(seen,default=999),
          'opposite',min(v[3]for v in rows),'hist',sorted(Counter(seen).items())[:12],'wrong',len(fail),flush=True)
    assert not fail,fail[:5]
    if doc['refs']:
        distribution=[]
        for i,states in doc['refs']:
            distribution.append(max((t for t,j in states if t+rows[j][2]<=400),default=-1))
        print('adopt',len(distribution),sorted(Counter(distribution).items()),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:verify(name)


