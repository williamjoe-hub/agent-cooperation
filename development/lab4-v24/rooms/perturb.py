"""Estimate whether a reachable hand change can unblock selected developmental stalls."""
from counterpose import *
from robust import journeys

def possible(k,z,t):
    s,b,h,g,p,it=z
    taken=dict(it);q=b//4
    paths=journeys(k,s,q)
    if h!=1:
        for x in k.counters:
            if x in taken or x not in paths:continue
            c=min((len(path),pose)for pose,path in paths[x])
            yield c[0],(c[1],b,1,g,p,tuple(sorted((*it,(x,h))))),(x,)
    else:
        targets=set(taken)|{9,61}
        for x in targets:
            if x not in paths:continue
            c=min((len(path),pose)for pose,path in paths[x])
            item=taken.get(x,3 if x==9 else 5)
            yield c[0],(c[1],b,item,g,p,tuple(y for y in it if y[0]!=x)),(x,)
def path(k,z,t):
    for dt,y,cmd in possible(k,z,t):
        yield dt,y,cmd
        for ds,r,n in possible(k,y,t):
            if n==cmd:continue
            yield dt+ds,r,cmd+n

def inspect_hand(tag,mode,names):
    k=kitchen(initial(public()[9],1))
    for name in names:
        actor=Quick(Fixed(name,[6272],1),k)
        found=0
        for i,j,t,z,n in sorted(snapshots(tag,mode,name),key=lambda r:-r[-1]):
            s,b,h,g,p,it=z
            if n<68 or p[0]in range(1,21)or p[1]in range(1,21):continue
            if found>=3:break
            found+=1
            q=b//4
            positions={s}|{u for u,a,d in accessible(k,s,q)}
            def quality(y,c):
                pos=[y[0]]+[u for u,a,d in accessible(k,y[0],q)if d+c<=25]
                values=rates(k,actor,y,t,pos)
                idx=int(np.argmax(values))
                return values[idx],pos[idx],values[0]
            first=quality(z,0)
            print(name,i,j,t,n,z,'base',np.round(first,4),flush=True)
            records=[]
            for c,y,cmd in path(k,z,t):
                if c>20:continue
                v,u,near=quality(y,c)
                rank=float(v)/(1+.06*c)
                records.append((rank,cmd,c,u,round(float(v),4),round(float(near),4)))
            for l in (1,2):
                out=sorted((r for r in records if len(r[1])==l),reverse=True)
                print('top',l,[r[1:]for r in out[:4]])
            bycell=[r[1:] for r in records if r[1]in ((14,),(26,),(14,61),(26,61),(14,9),(26,9),(30,),(21,),(12,))]
            print('near',bycell)
if __name__=='__main__':
    inspect_hand(sys.argv[1],sys.argv[2],dict(mosaic=MOSAIC,warm=WARM,all=WARM+MOSAIC)[sys.argv[3]])

