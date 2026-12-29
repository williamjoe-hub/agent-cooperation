"""Record training trajectories against local cohorts, never using evaluation panel weights."""
from agents19 import *
from responder import encode_key
TYPES=['balanced delivery patient'.split(),'team coop clerk moss rose birch lilac weave'.split(),'pg0 pg1 pg2 pg3 pg4 pg5 pg6 dev0 dev1 dev3'.split()]
def run(job):
    m,group,n=job
    spec=layout(str(m));k=kitchen(initial(spec,1))
    a=Agent(R/'base')
    labels=[]
    for name in TYPES[group]:
        if group==2 and (m in (2,3,6,8,0) or m==5 and name in 'pg1 pg2 pg3 pg4'.split()):continue
        if group==1 and m in (2,3,8):continue
        for i in (0,1):
            s=734812+m*24980+sum(map(ord,name))*103
            seeds=[s+j for j in range(n)]
            a.reset([v+i+101 for v in seeds],i)
            b=actor(name,str(m),[v+102-i for v in seeds],1-i)
            obs=[initial(spec,u)for u in seeds]
            for o in obs[1::2]:o['players'].reverse()
            z=[encode(k,o)for o in obs]
            keys=[[]for x in obs]
            count=np.zeros(n,dtype=int)
            for t in range(400):
                us=a.act_batch(obs);vs=b.act_batch(obs)
                for j,x in enumerate(z):
                    u,v=us[j],vs[j]
                    y,r=step(k,x,*((v,u) if i else (u,v)))
                    key=encode_key(x,i)
                    if key>=0:keys[j].append((key,u,v,t,r))
                    z[j]=y;obs[j]=decode(k,y,t+1);count[j]+=r
            labels.append((name,i,count.tolist()))
            file=D/'corpus'/f'{m}-{group}-{name}-{i}.bin'
            np.array(sum(keys,[]),dtype=[('code','<u8'),('own','u1'),('other','u1'),('t','<u2'),('r','<u4')]).tofile(file)
    print(m,group,len(labels),sum(sum(x[2])for x in labels),flush=True)
    save(D/'corpus'/f'{m}-{group}.json',labels)
if __name__=='__main__':
    (D/'corpus').mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(sys.argv[1]))as pool:
        jobs=[(m,g,n)for g,n in ((0,9),(1,4),(2,4)) for m in (9,7,4,5,1,6,3,8,2,0) if not(g and m in (2,3,8,0)) and not (g==2 and m==6)]
        list(pool.map(run,jobs))

