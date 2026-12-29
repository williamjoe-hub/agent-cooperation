from explore import *
from collections import defaultdict

def paths():
    data=np.load(R/'base/skills.npz')
    unique=set()
    for s,t,p in zip(*(data[q+'9'].tolist() for q in ('poses','orders','move'))):
        if t[12]>400:continue
        a=tuple(p[:t[12]])
        if a[-300:] in unique:continue
        unique.add(a[-300:])
        yield tuple(s),a
    for rec in json.loads((V/'v5/v4/logs/retime.json').read_bytes())['rows']:
        if rec['idx']!=9 or len(rec['times'])!=13:continue
        p=rec['path']
        a=tuple(int(u)*6+int(v)for u,v in zip(p[::2],p[1::2]))[:rec['times'][-1]]
        if a[-300:] in unique:continue
        unique.add(a[-300:])
        yield tuple(rec['start']),a
    for name in sys.argv[1:]:
        for row in json.loads((D/(name+'.json')).read_bytes()):
            if len(row['times'])==13:
                a=tuple(row['actions'])
                if a[-300:] not in unique:
                    yield tuple(row['start']),a
                    unique.add(a[-300:])

def anchors(k,s,p):
    z=(*s,1,1,(23,23),())
    n=0
    for t,c in enumerate(p):
        u,v=divmod(c,6)
        x,y,a,b,timers,stock=z
        key=(x//4,y//4,a,b,tuple(max(20,h) for h in timers),stock,n)
        yield t,key,z
        z,r=step(k,z,u,v)
        n+=r
    assert n==13
def main():
    rows=list(paths())
    print('initial',len(rows),flush=True)
    k=kitchen(initial(maps[9],0))
    for it in range(12):
        best=min(len(p) for s,p in rows)
        cache=defaultdict(dict)
        for ri,(s,p) in enumerate(rows):
            for t,key,z in anchors(k,s,p):
                suffix=p[t:]
                choice=cache[key].get(suffix[:25])
                if not choice or len(suffix)<len(choice[0]):cache[key][suffix[:25]]=(suffix,ri)
        candidates={}
        for ri,(s,p) in enumerate(rows):
            for t,key,z in anchors(k,s,p):
                for suffix,idx in cache[key].values():
                    if t+len(suffix)>=len(p) or t+len(suffix)>best+5:continue
                    new=p[:t]+suffix
                    if new in candidates:continue
                    ticks=check(s,new,k)
                    if len(ticks)<13:continue
                    candidates[new]=s
        print('pass',it,best,len(candidates),flush=True)
        if not candidates:break
        old=set(rows)
        rows=list(dict.fromkeys(sorted(rows+[(s,p) for p,s in candidates.items()],key=lambda v:len(v[1]))))[:200]
        if old==set(rows):break
    print('best',len(rows[0][1]))
    (D/'spliced.json').write_text(json.dumps([dict(start=s,actions=p,times=check(s,p,k))for s,p in rows[:30]]))
if __name__=='__main__':main()
