"""Offline diagnosis of motion sensitivity to partner pose in long development stalls."""
from quick import *
from oxygen import accessible
from collections import Counter

def snapshots(tag,mode,name):
    found=set()
    for i in (0,1):
        for j,tr in enumerate(read(D/tag/(name+'-'+mode+f'.t{i}.json'))):
            start=0
            while start<399:
                stop=start+1
                while stop<400 and tr[stop][1]//4==tr[start][1]//4 and tr[stop][2:4]==tr[start][2:4]:stop+=1
                if stop-start>=26:
                    t=(start+stop)//2
                    s,b,h,g,p,it,*_=tr[t]
                    z=s,b,h,g,tuple(p),tuple(map(tuple,it))
                    if (z[1:],t>360)not in found:
                        yield i,j,t,z,stop-start
                        found.add((z[1:],t>360))
                start=stop
def rates(k,actor,z,t,poses,h=None):
    s,b,old,g,p,it=z;q=b//4
    h=old if h is None else h
    v=[]
    for u in poses:
        state=(u,b,h,g,p,it)
        actor.act(state,t,0)
        prob=np.diff([0]+actor.cache[state,t>360])
        v.append(sum(prob[j] for j,x in enumerate(k.moves[b][:4])if x//4 not in (u//4,q)))
    return np.array(v,dtype=float)
def inspect(tag,mode,names):
    k=kitchen(initial(public()[9],1))
    actors={n:Quick(Fixed(n,[6272],1),k)for n in WARM+MOSAIC}
    rows=[]
    for name in names:
        assert name in actors
        count=0
        for i,j,t,z,n in snapshots(tag,mode,name):
            s,b,h,g,p,it=z;q=b//4
            entries=accessible(k,s,q)
            poses=[s]+[x[0]for x in entries]
            dist=np.array([0]+[x[2]for x in entries],dtype=float)
            actual=rates(k,actors[name],z,t,poses)
            expected=np.mean([rates(k,a,z,t,poses)for r,a in actors.items() if r!=name],0)
            top=np.argsort(-expected)[:10];near=np.argsort(-expected/(1+dist*.33))[:10]
            alt=[]
            for hand in (1,3,5,9):
                alt.append(float(np.max(rates(k,actors[name],z,t,poses,hand))))
            r=(n,name,i,j,t,z[:5],len(poses),np.round([actual[0],actual.max(),actual[dist<=3].max(),
                actual[top[0]],actual[top].max(),actual[near].max(),actual.mean()],4).tolist(),np.round(alt,4).tolist(),
                [poses[q]for q in np.argsort(-actual)[:4]], [poses[q]for q in top[:4]])
            rows.append(r);count+=1
        print(name,'blocks',count,flush=True)
        for a in actors.values():a.cache.clear()
    rows.sort(reverse=True)
    for row in rows[:24]:print(*row)
    if rows:
        print('hit, reach all, near3, transferred first and ten, distance weighted ten, average',np.mean([r[7]for r in rows],0).round(4))
        print('unresponsive',sum(r[7][1]<.001 for r in rows),sum(r[0] for r in rows if r[7][1]<.001),
              'of',len(rows),sum(r[0]for r in rows))
        print('unresponsive after switch',sum(max(r[8])<.001 for r in rows),sum(r[0]for r in rows if max(r[8])<.001))
if __name__=='__main__':
    inspect(sys.argv[1],sys.argv[2],dict(mosaic=MOSAIC,warm=WARM,all=MOSAIC+WARM)[sys.argv[3]])

