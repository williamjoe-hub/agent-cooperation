from audit_ferry24 import *
from deadline24 import End
from copy import deepcopy
def one(data,configs):
    m,name,seed,n,spec=[data[j]for j in ('m','peer','seed','n','map')]
    output=[[]for _ in configs]
    k=kitchen(initial(spec,0))
    prefix=400-max(cfg[0]for cfg in configs)
    for i in (0,1):
        seeds=[seed+7133*l for l in range(n)]
        b=partner(name,m,[s+2-i for s in seeds],1-i)
        logs=data['traces'][i*n:i*n+n]
        for t in range(prefix):
            bp=b.act_batch([decode(k,canonical(line[t]),t)for line in logs])
            for j,action in enumerate(bp):assert logs[j][t][7-i]==action
        states=[deepcopy(r.bit_generator.state)for r in b.rng]
        start=[r['score']-sum(step(k,canonical(w),w[6],w[7])[1]for w in logs[j][prefix:]) for j,r in enumerate(data['runs'][i*n:i*n+n])]
        for idx,cfg in enumerate(configs):
            for r,rs in zip(b.rng,states):r.bit_generator.state=rs
            z=[canonical(line[prefix]) for line in logs]
            obs=[decode(k,q,prefix)for q in z];counts=start.copy();applied=[0]*n
            controllers=[End()for j in range(n)]
            for t in range(prefix,400):
                bp=b.act_batch(obs)
                for j,q in enumerate(z):
                    rec=logs[j][t]
                    u=None if logs[j][t-1][-1]else controllers[j].act(k,q,i,t,cfg)
                    if u is None:
                        assert not applied[j]and canonical(rec)==q and rec[7-i]==bp[j]
                        u=rec[6+i]
                    else:applied[j]+=1
                    x,y=(bp[j],u) if i else (u,bp[j])
                    z[j],inc=step(k,q,x,y);counts[j]+=inc
                    obs[j]=decode(k,z[j],t+1)
            for j,r in enumerate(data['runs'][i*n:i*n+n]):
                output[idx].append(dict(m=m,peer=name,old=r['score'],new=counts[j],idx=j,role=i,left=r['left'],active=r['active'],applied=applied[j]))
    return output
if __name__=='__main__':
    layouts=sys.argv[1].split(',');tests=sys.argv[2].split(',');n=int(sys.argv[3])
    configs=[(int(x),int(y))for x in sys.argv[4].split(',')for y in sys.argv[5].split(',')]
    label=sys.argv[6]
    for layout in layouts:
        aggregate=[[]for _ in configs]
        for g in tests:
            results=[[]for _ in configs]
            for job in jobs(g,layout,n):
                data=cached(*job,None,True)
                trial=one(data,configs)
                for l,line in enumerate(trial):results[l].extend(line)
                print('done',job[0],job[1],flush=True)
            for l,rows in enumerate(results):
                aggregate[l].extend(rows)
                print(layout,g,configs[l],summarize(rows),flush=True)
        for cfg,rows in zip(configs,aggregate):print('aggregate',layout,cfg,summarize(rows),flush=True)
        save(D/f'end-{label}-{layout}.json',dict(archive=BASE,results=aggregate,configs=configs))
