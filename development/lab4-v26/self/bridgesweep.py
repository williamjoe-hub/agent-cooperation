from probe26 import *
import bridge26 as b
def assess(j,width,cap,mode,feed):
    power()
    k,row,spec,a=readj(j)
    old=row['base']['score']
    goal=min(old)+1
    t0=time.process_time()
    p=b.search(k,goal,cap,width,mode,feed)
    dt=time.process_time()-t0
    if not p:
        print(j,goal,cap,width,mode,feed,'failed',round(dt,2),flush=True);return
    actual={}
    details=[]
    for i,z in enumerate(row['initial']):
        z=tuplez(z)
        start=z;feeder=int(z[1]in k.feed)
        path=tuple(divmod(x,6)for x in a[:,i].tolist())
        init=step(k,step(k,z,*path[0])[0],*path[1])[0]
        candidate,v=b.realize(k,start,feeder,p,470)
        details.append((len(candidate),feeder))
        for t,ab in enumerate(path[:17]):
            if t in (0,2,4,8,12,16) and old[i]<goal:
                if b.join(k,z,path[t:],init,p,400-t,goal):
                    actual[t]=actual.get(t,0)+1
            z,r=step(k,z,*ab)
    print(j,goal,cap,width,mode,feed,'jobs',len(p),'gain',actual,'time',round(dt,2),'best',min(details),flush=True)
    return dict(plan=p,stats=actual,len=details,cpu=dt)
if __name__=='__main__':
 out={}
 for width,cap,mode,feed in [(w,c,4,0)for c in (2,3)for w in (64,80,100,128,160,210)]:
  for j in [24,34,39,44,29]:
    out[str((j,width,cap,mode,feed))]=assess(j,width,cap,mode,feed)
    (WORK/'bridgesweep.json').write_text(json.dumps(out))


