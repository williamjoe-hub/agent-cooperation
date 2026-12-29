"""Retiming search over the two cooks' pickup-to-drop job streams."""
from agents20 import *
from input20 import compile_policy
import random,subprocess
def extract(k,u,path):
    z=tuple(p if p>0 else -4*p for p in u)+(1,1,(23,23),())
    trips=[[],[]]
    for t,(b,c) in enumerate(path):
        y=step(k,z,b,c)[0]
        for i in (0,1):
            if z[i+2]!=y[i+2]:
                p=z[i];site=p//4+(-k.w,k.w,1,-1)[p%4]
                if z[i+2]==1:trips[i].append([])
                trips[i][-1].append((site,y[i+2]))
        z=y
    return tuple(tuple(tuple(x) for x in q if x[-1][-1]==1)for q in trips)
def run():
    m=9
    spec=public()[m];o=initial(spec,1);k=kitchen(o)
    key=tuple(map(tuple,o['objects']))
    agent=Agent(R/'base')
    u,d,path=agent.bonus[key][0]
    start=(43,55)
    source=(V/'src/reschedule.cpp').read_text()
    source=source.replace('int n,limit,count;','int n,limit,count;while (cin.good()){').replace("cout<<solve5(st,limit)<<'\\n';","cout<<solve5(st,limit)<<endl;").replace('cin>>width5>>precision>>n;', 'if(!(cin>>width5>>precision>>n))break;')+'}\n'
    (D/'cycle20.cpp').write_bytes(source.encode())
    exe=compile_policy('cycle20')
    p=subprocess.Popen([str(exe)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    p.stdin.write(str(k.w)+' '+str(len(spec['grid']))+'\n'+'\n'.join(spec['grid']).replace(' ','.')+'\n')
    def check(gs,width=12):
        row=[width,1,1,397]
        for s,seq in zip(start,gs):
            lst=sum(seq,());row.extend([s,len(lst)]);row.extend(v for a in lst for v in a)
        p.stdin.write(' '.join(map(str,row))+'\n');p.stdin.flush()
        v=p.stdout.readline().strip()
        if v=='-'or not v:return
        route=[(int(a),int(b)) for a,b in zip(v[::2],v[1::2])]
        return route
    g=extract(k,u,path);rng=random.Random(433236)
    pool=[(len(path),g)];seen=set();best=391
    for it in range(14000):
        source=rng.choice(pool)[1]
        a=[list(v) for v in source]
        if it>=3:
            for _ in range(1+int(rng.random()<.16)):
                i=rng.randrange(2);j=rng.randrange(len(a[i]))
                typ=rng.randrange(7)
                if typ<3:
                    l=min(len(a[i])-1,max(0,j+rng.choice([-3,-2,-1,1,2,3])))
                    a[i][l],a[i][j]=a[i][j],a[i][l]
                elif typ<5:
                    a[1-i].insert(round(j*len(a[1-i])/len(a[i]))+rng.randrange(-3,4),a[i].pop(j))
                else:
                    left,right=rng.sample([12,21,30],2) if rng.random()<.8 else (14,23)
                    l=round(j*len(a[1-i])/len(a[i]))+rng.randrange(-2,3)
                    for r,b in [(i,j),(1-i,l)]:
                        for t in range(max(0,b),min(len(a[r]),b+3)):
                            a[r][t]=tuple((right if c==left else left if c==right else c,h)for c,h in a[r][t])
        a=tuple(map(tuple,a))
        if it>=3 and a in seen:continue
        seen.add(a)
        route=check(a, [256,48,16][it] if it<3 else 14)
        if not route:continue
        if len(route)<=min(best+3,395):
            pool.append((len(route),a));pool.sort(key=lambda x:x[0]+4*rng.random());pool=pool[:35]
        if len(route)<best:
            z=start+(1,1,(23,23),());reward=0
            for b,c in route:z,d=step(k,z,b,c);reward+=d
            if reward==13:
                best=len(route);print(it,best,flush=True)
                save(D/'path20.json',dict(start=start,moves=route))
                if best<=383:break
    p.stdin.close();p.wait()
if __name__=='__main__':run()

