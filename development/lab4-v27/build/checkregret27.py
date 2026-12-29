from select27 import *
from auction27 import Buyer,weights
from dynamics import step
def check(m,net,at,variant=1,n=12):
    env=Contest(m)
    env.rows=env.rows[::7].copy()
    env.ids=env.ids[::7].copy();env.uniform=env.uniform[::7].copy();env.early=env.early[::7].copy()
    res,h,x=env.evaluate(net,at,variant,n=n,check=True)
    k=kitchen(initial(public()[m],1));err=0;checked=0
    for j in range(n):
        x0=env.rows[j,0];i=env.ids[j,0]
        z=(*x0[:2][::1-2*i].astype(int).tolist(),1,1,(23,23),())
        a=Buyer(k,z,i,m,TEAMS[m],weights(net+'/net'+str(at)),parameters(m,variant))
        total=0
        for t in range(400):
            u,b,route,cum=h[j,t].tolist()
            if t:a.observe(z,last,t)
            if route>=0:
                if x[j,t,0]!=0:
                    act,obs,score=a.compare(z,t)
                    w=np.concatenate((obs,score))
                    diff=np.abs(x[j,t]-w)
                    err=max(err,float(diff.max()));checked+=1
                    loc=np.flatnonzero(diff>3.e-5)
                    if len(loc):raise ValueError((m,j,t,loc[:10],x[j,t,loc[:10]],w[loc[:10]]))
                else:act=a.act(z,t)
                assert u==act and route==a.prev,(m,j,t,u,act,route,a.prev)
            z,g=step(k,z,*((b,u)if i else(u,b)))
            total+=g;assert total==cum
            last=u
    info=dict(m=m,net=net,at=at,variant=variant,checks=checked,steps=n*400,max_abs_error=err)
    save(ROOT/'logs'/f'arbitrate-parity-{net}-{at}.json',info);print(info,flush=True)
if __name__=='__main__':
    guard(3950)
    check(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),*map(int,sys.argv[4:]))
