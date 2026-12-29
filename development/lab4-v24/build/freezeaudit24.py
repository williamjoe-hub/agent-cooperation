from lab24 import *
import argparse,collections
def run(tag,m,name,i,j,count=1):
    src=R/'base' if tag=='base' else R/'candidates'/tag/'src'
    sys.path.insert(0,str(src))
    from submission import Agent
    from dynamics import initial,step,encode,decode
    from core import kitchen
    from scratchbench24 import Actor
    f=next((x for x in [D/'records'/l/f'{m}_{name}.json'for l in ('outside','base')] if x.exists()),None)
    sd=read(f)['seed']if f else 12855022
    seeds=[sd+10739*l+767*m for l in range(j,j+count)]
    a=Agent(src);a.reset([s+1+i for s in seeds],i)
    ss=[s+2-i for s in seeds]
    b=Actor(m,name,ss,1-i) if '-' in name else opponent(name,m,ss,1-i)
    spec=public()[m];obs=[initial(spec,s)for s in seeds]
    for x in obs[(1-j%2)::2]:x['players'].reverse()
    k=kitchen(obs[0]);zs=[encode(k,x)for x in obs]
    logs=[[]for _ in zs]
    sold=[0]*count
    for t in range(400):
        us=a.act_batch(obs)
        vs=b.act_batch(obs)
        for l,(z,u,v)in enumerate(zip(zs,us,vs)):
            e=a.sessions[l];w=getattr(e,'record24',None)
            y,d=step(k,z,*((v,u)if i else(u,v)))
            sold[l]+=d
            logs[l].append((z,u,v,sold[l],w.last if w else -1))
            zs[l]=y;obs[l]=decode(k,y,t+1)
    return logs
def overview(log,i,m):
    counts=collections.Counter()
    prev=None;last=0;g=collections.Counter()
    for t,(z,u,v,num,w) in enumerate(log):
        key=(z[2],z[3],tuple(max(p,20)for p in z[4]),z[5])
        if key!=prev:
            if t-last>=18:
                parts=[[(e[0][x]//4,e[1+(x^i)])for e in log[last:t]]for x in (i,i^1)]
                counts[(last,t,str(prev))]=[collections.Counter(p).most_common(3)for p in parts]
            prev=key;last=t
        g[w]+=1
    print(m,i,'orders',log[-1][3],'modes',g.most_common(4))
    for x in sorted(counts,key=lambda k:k[0]-k[1])[:3]:print(' ',*x,*counts[x])
def trace(log,i,m,lo,hi):
    k=len(public()[m]['grid'][0])
    def pos(num):return f'{num//4%k}{num//4//k}'+ar[num%4]
    ar='UDRL.I'
    for t,(z,u,v,n,w)in enumerate(log):
        if lo<=t<hi:print(f'{t:3d} {n:2d}',pos(z[i]),z[2+i],ar[u],pos(z[i^1]),z[3-i],ar[v],w,*z[4],z[5])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('jobs',nargs='+')
    p.add_argument('--detail',nargs=2,type=int)
    c=p.parse_args()
    for job in c.jobs:
        m,n,i,j=job.split(':')
        print(job)
        results=run(c.tag,int(m),n,int(i),int(j))
        if c.detail:trace(results[0],int(i),int(m),*c.detail)
        else:overview(results[0],int(i),int(m))
