"""Explore all jobs using one designated temporary counter in a direct path."""
from cadence24b import Shift,Motion,incident
from exact_direct import Solver
from vault35 import pantry
from inspect_routes import D,get,step
from baseline import clean,mem
from screen24 import wait_memory
from time import perf_counter
import gc,json,sys


class Shelf(Shift):
    def __init__(self,k,c,items=(3,5,9),full=True,stretch=64,gap=100):
        pose=next(s for s,q in k.dist[c].items()if q==1)
        super().__init__(k,((c,3,pose,pose),),stretch,0)
        self.stash={3:(),5:(),9:()}
        self.shelf=c
        self.items=items;self.full=full;self.gap=gap
        self.shelved={}
        self.plate=tuple(min(k.link[k.plates[0],p],k.link[k.plates[0],c]+k.link[c,p])for p in k.pots)
        self.preserved=tuple(k.link[c,p]for p in k.pots)

    def jobs(self,a,b,v,w,s):
        s=abs(s)
        key=(a,b,v,w,s)
        out=self.shelved.get(key)
        if out is not None:return out
        if len(self.shelved)>12000:self.shelved.clear()
        if a==1 and self.full:
            out=[(y,0,h,0,s)for j,h in enumerate((3,5))for y in self.at[j]]
        else:
            out=[(y,d,t,j,s)for y,d,t,j,_ in super().jobs(a,b,v,w,0)]
        if a==1 and s:
            out.extend((y,0,10+s,0,0)for y in self.at[5])
        if not s and a in self.items:
            out.extend((y,0,1,0,a)for y in self.at[5])
        self.shelved[key]=out
        return out

    def options(self,z):
        x, ms, a, b, v, w, s = z
        mask = ms >> self.n
        n = self.n
        A = self.jobs(a, b, v, w, s)
        B = self.jobs(b, a, v, w, -s)
        reach = self.addr(x, mask)
        l0 = l1 = 200
        if A and B:
            for y, rest, _, _, stock in A:
                if stock and not s:
                    continue
                d = reach[y][0] + 1
                val = rest if rest > d else d
                if val < l0:
                    l0 = val
            for y, rest, _, _, stock in B:
                if stock and not s:
                    continue
                d = reach[y + n][0] + 1
                val = rest if rest > d else d
                if val < l1:
                    l1 = val
        gap = self.gap
        for flip, tasks, flag, peer, other in ((0, A, 0, l1, b), (1, B, n, l0, a)):
            for y, rest, new, i, g in tasks:
                V = (23 if new == 9 else v - 1) if i == 1 else -1
                W = (23 if new == 9 else w - 1) if i == 2 else -1
                reward = int(i == 3)
                if flip and not rest and ms >> y & 1:
                    child = (
                        y,
                        1 << (n + x),
                        new,
                        other,
                        v if V < 0 else V,
                        w if W < 0 else W,
                        g,
                    )
                    yield child, 0, reward, 1
                limit = peer + gap
                if g:
                    if s or other != 1:
                        limit = peer + 1
                    else:
                        limit = peer + gap + 2
                if self.full:limit=200
                if rest > limit or reach[y + flag][0] >= limit:
                    continue
                for d, out in self.after(x, mask, y + flag, rest):
                    if d > limit:
                        break
                    m = incident(v, d) if V < 0 else V
                    r = incident(w, d) if W < 0 else W
                    yield (y, out, new, other, m, r, g), d, reward, flip

    def edges(self,z):
        for child,dt,r,f in self.options(z):
            x,m,a,b,v,w,s=child
            if a%10!=5 and b%10!=5:
                p,q=self.preserved if s==5 else self.plate
                vv=0 if 0<v<=min(20,p) else v
                ww=0 if 0<w<=min(20,q) else w
                if vv!=v or ww!=w:child=(x,m,a,b,vv,ww,s)
            yield child,dt,r,f


def candidates(k,mode):
    corners=[c for c in k.counters if sum(v==1 for v in k.dist[c].values())>=2]
    fresh=[r[0]for r in pantry(k,(),1,items=(3,5,9))]
    if mode=='turn':return corners
    if mode=='near':return list(dict.fromkeys(fresh))
    if mode=='all':return list(dict.fromkeys(corners+fresh))
    return [int(mode)]


def trial(m,c,choice,rows):
    doc,k,zs,paths=get(m)
    seeds=zs[:];later=[]
    for z,path in zip(zs,paths):
        for a,b in path[:12]:z,_=step(k,z,a,b)
        if not z[5]:seeds.append(z)
        later.append(z)
    options=dict(
        full=dict(items=(3,5,9)),
        onion=dict(items=(3,)),
        soup=dict(items=(9,)),
        plate=dict(items=(5,)),
        triage=dict(items=(3,5,9),full=False,stretch=2,gap=5)
    )
    net=Shelf(k,c,**options[choice])
    t=perf_counter()
    g=Solver(k,seeds,cap=215000,network=net)
    first=[];late=[];better=0
    for i,z in enumerate(zs):
        count=rows['orders'][i]
        val,_=g.best(z,400)
        first.append(val-count)
        if not later[i][5]:
            value,path=g.best(later[i],388)
            late.append(max(0,value-count))
        else:late.append(0)
    return dict(c=c,choice=choice,states=len(g.states),edges=len(g.edges),time=round(perf_counter()-t,3),mem=mem(),first=first,late=late)

if __name__=='__main__':
    choice,mode,*maps=sys.argv[1:]
    p=D/f'counter_{choice}.json'
    data=json.loads(p.read_text())if p.exists()else {}
    current=json.loads((D/'direct_bound.json').read_text())
    for m in maps:
        doc,k,zs,paths=get(m)
        for c in candidates(k,mode):
            key=f'{m}_{c}'
            if key not in data:
                clean();gc.collect();wait_memory()
                try:x=trial(m,c,choice,current[m])
                except OverflowError as exc:
                    print(key,'oversize',exc,flush=True)
                    continue
                data[key]=x;p.write_text(json.dumps(data))
            row=data[key]
            print(key,row['states'],row['edges'],'delta0',sum(max(0,v)for v in row['first']),'loss',sum(min(0,v)for v in row['first']),'delta12',sum(row['late']),'time',row['time'],'mem',row['mem'][0],flush=True)
