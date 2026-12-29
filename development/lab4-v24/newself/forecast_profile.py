"""Two agents, sixteen matching initial states and 400 simultaneous steps."""
from baseline import D,FAM,maps,seeds,kitchen,choose,initial,encode,decode,step,generate,mem,avail
import sys,gc,os,time,json,hashlib
import numpy as np
import importlib
from transfer8 import realized
from pair22 import Team as Prior
def bench(f,m,mod,batch=16,baseline=False,verbose=True,target='hold'):
    spec=generate(f,m)
    episodes=seeds(FAM.index(f),m%10000,batch)
    observations=[initial(spec,i) for i in episodes]
    k=kitchen(observations[0])
    opt=choose(k.vector,dict(np.load(D.parent/'base/model.npz')))
    cls=Prior if baseline else mod.Team
    role0=[cls(opt)for _ in episodes]
    role1=[cls(opt)for _ in episodes]
    start=[encode(k,obs)for obs in observations]
    zs=start[:]
    saved=None
    orders=[0]*batch
    p0=[];p1=[];t0=[];t1=[];c0=[];c1=[]
    peak=[]
    for t in range(400):
        a=time.perf_counter()
        b=time.process_time()
        left=[x.pair(o)for x,o in zip(role0,observations)]
        u=time.perf_counter()
        v=time.process_time()
        right=[x.pair(o)for x,o in zip(role1,observations)]
        w=time.perf_counter()
        c=time.process_time()
        t0.append(u-a);t1.append(w-u);c0.append(v-b);c1.append(c-v)
        if verbose and (t<32 or t==399) and (t0[-1]+t1[-1]>.01 or t in (18,20,22,25,31,399)):
            print(t,'wall',round(t0[-1],3),round(t1[-1],3),'cpu',round(c0[-1],3),round(c1[-1],3),'mem',mem(),'available',avail(),flush=True)
        if t<33:peak.append(mem())
        assert right==left,(t,left,right)
        if t==24:saved=[x.actions for x in role0]
        pairs=[]
        for i,(a,b)in enumerate(zip(left,right)):
            h,g=a[0],b[1]
            assert type(h) is int and type(g)is int and 0<=h<6 and 0<=g<6
            z,d=step(k,zs[i],h,g)
            orders[i]+=d
            zs[i]=z
            pairs.append(h*6+g)
        p0.append(pairs)
        observations=[decode(k,z,t+1)for z in zs]
    orig=[]
    if (D/'records'/f'{f}_{m}.json').is_file():
        old=json.loads((D/'records'/f'{f}_{m}.json').read_text())
        orig=list(map(len,old['orders']))[:batch]
        for i,seq in enumerate(old['path'][:batch]):
            assert [row[i] for row in p0[:12]]==seq[:12],(m,i)
    diff=[x-y for x,y in zip(orders,orig)]
    assert min(diff)>=0
    info={'f':f,'mapseed':m,'episode_seeds':episodes,'starts':start,'base':orig,'now':orders,'gain':diff,'steps':len(episodes)*400,'digest':hashlib.sha256(bytes(sum(p0,[]))).hexdigest(),'wall0':t0,'wall1':t1,'cpu0':c0,'cpu1':c1,'mem':peak}
    out=D/target
    out.mkdir(exist_ok=True)
    (out/f'{f}_{m}.json').write_text(json.dumps(info))
    print(f,m,'mean',float(np.mean(orig)),float(np.mean(orders)),'gain',sum(diff),'joint_wall',round(sum(t0+t1),3),round(max(t0+t1),3),'cpu',round(sum(c0+c1),3),round(max(c0+c1),3),'mem',mem(),flush=True)
    return info
if __name__=='__main__':
    module=sys.argv[1]
    mod=importlib.import_module(module)
    for n in sys.argv[2:]:
        while avail()<1150:time.sleep(6)
        m=int(n)
        f=next((f for f in FAM if (D/'records'/f'{f}_{m}.json').exists()),None)
        if f is None:
            f=next(f for f,i in maps('test',48)if i==m)
        bench(f,m,mod,baseline=module=='pair22',target='bench_'+module)
        from baseline import clean
        if hasattr(mod,'layout'):mod.layout.cache_clear()
        clean()
        if mem()[0]>1300 or mem()[1]>1400:break



