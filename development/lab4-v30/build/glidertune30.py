from glider30 import *
base=np.array([.177,.712,.0071,.967,.112,.078,.0097,.035,.0031,.046,.020,.019,.006,.001,0,.007],'f')
def tune(m,total):
    budget(2760)
    k,d=setup(public()[m])
    rng=np.random.default_rng(40678+m)
    z=starts(k,public()[m],8,322041)
    entries=[]
    p=HOME/'studies'/'glide'
    p.mkdir(exist_ok=True)
    begin=time.time()
    for j in range(total):
        params=base.copy()
        params*=np.exp(rng.normal(size=16)*np.array([.24,.22,.37,.15,.5,.42,.51,.79,.61,.45,.6,.6,.6,.4,0,0]))
        if j&4:params[10:12]*=.16
        if j&16:params[12]*=-.3
        slot=int(rng.choice([1,2,3,4,6]))
        mode=int(rng.choice([0,1,3,9,16,17,19,24,25,31]))
        if j==0:slot=3;mode=3;params=base.copy()
        results=[]
        for how in (0,1):
            r,h,x,y=sample(d,z[how::4].copy(),how,80,400,400,400,params,-1,slot,mode)
            for row in y:
                t=np.flatnonzero(np.diff(row,prepend=0))
                results.append(round(float(row[-1]+.023*(400-t[-1]) if len(t) else 0.),3))
        score=float(np.mean(results))
        entries.append((score,j,results,params.tolist(),slot,mode))
        if j%25==0:
            save(p/f'fit{m}.json',sorted(entries,reverse=True))
            top=max(entries)
            print(m,j,round(time.time()-begin,1),top[:3],top[-2:],flush=True)
    keep=sorted(entries,reverse=True)[:6];save(p/f'fit{m}.json',sorted(entries,reverse=True))
    for rate,j,s,weights,slot,mode in keep:
        vals=[]
        for how in (0,1,2):
            r,h,x,y=sample(d,z,how,140,165,400,65,np.array(weights,'f'),679485+43*how,slot,mode)
            vals.extend(r[:,0].tolist())
        print(m,j,rate,'noise',round(float(np.mean(vals)),3),vals,flush=True)
if __name__=='__main__':tune(int(sys.argv[1]),int(sys.argv[2]))
