"""Add public open-room schedules only where the previous 30 steps are preserved."""
from pack26 import *
import itertools,collections

def five(name):
    Q,A,R=read(5)
    data=json.loads((WORK/f'{name}.json').read_text())
    W=outputs(name)
    k,g=public(5)
    desired={}
    key={(int(x),int(y)):i for i,(x,y)in enumerate(Q)}
    for i,states in data['refs']:
        t,j=max(((t,j)for t,j in states if t+W[j][2]<=400),default=(0,-1))
        if t!=30:continue
        new=tuple(divmod(x,6)for x in A[i,:t].tolist())+W[j][4]
        x,y=Q[i].tolist()
        if len(new)<400:new=new[:-1]+((4,4),)*(400-len(new))+new[-1:]
        assert len(new)==400
        poses=tuple(u if next((a[h]for a in new if a[h]!=4),4)==5 else -(u//4)for h,u in enumerate((x,y)))
        allowed=[(p,)if p>=0 else tuple(range(-4*p,-4*p+4))for p in poses]
        users=tuple(key[z]for z in itertools.product(*allowed))
        if not all(np.array_equal(A[u,:30],A[i,:30])for u in users):continue
        desired[poses]=((x,y),new,users)
    return desired

def make():
    plans=five('m5a')
    Q,A,R=read(5)
    k,g=public(5)
    records=dict(np.load(WORK/'release'/'shortcuts24.npz'))
    idx=len(records)//4
    poses=[];orders=[];moves=[]
    total=0
    for p,(s,route,users)in plans.items():
        poses.append(s)
        steps=[];z=(*s,1,1,(23,23),())
        for t,(x,y)in enumerate(route):
            z,n=step(k,z,x,y);steps.extend([t+1]*n)
        assert len(steps)==13 and steps[-1]==400
        orders.append(steps)
        moves.append([6*x+y for x,y in route])
        total+=len(users)
    print('records',len(plans),'eligible',total,flush=True)
    for label,array,dtype in [('board',g,np.uint8),('poses',poses,np.uint16),('orders',orders,np.uint16),('move',moves,np.uint8)]:
        records[f'{label}{idx}']=np.asarray(array,dtype=dtype)
    path=WORK/'five.npz'
    np.savez_compressed(path,**records)
    cases=coord.load_library(path)[g]
    counts=Counter()
    worst=0
    for i,(x,y) in enumerate(Q.tolist()):
        z=(x,y,1,1,(23,23),())
        old=tuple(divmod(a,6)for a in A[i].tolist())
        begin=time.perf_counter()
        new=routes10.improve(k,z,old,cases)
        worst=max(worst,time.perf_counter()-begin)
        if new is old:
            counts[(12,400)]+=1;continue
        score=0
        for a,b in new:
            z,d=step(k,z,a,b);score+=d
        diff=next((t for t,(v,w) in enumerate(zip(old,new))if v!=w),400)
        assert score==13 and diff>=30
        counts[(13,diff)]+=1
    print('measured',counts,'gain',sum(n for (v,t),n in counts.items()if v==13)/len(Q),'worst',worst,'hash',hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':make()

