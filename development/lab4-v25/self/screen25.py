"""Generate local paired development cases solely inside the V25 seed segment."""
from setup25 import *
import hashlib,importlib
from cadence24 import Team as Basic
import submission
from copy import copy

F=('multiroom','bottleneck','open','ring','handoff')
generate=generator()

def session(template,ss,i):
    a=copy(template);a.reset([s+1+i for s in ss],i);return a

def assess(template,mod,j,holdout=False):
    m=(22840001+1013*j if holdout else 22000091+1009*j)
    ss=[(22920007+477*j+13*v if holdout else 22090201+1297*j+29*v)for v in range(16)]
    assert 22000000<=min(*ss,m) and max(*ss,m)<23000000
    f=F[j%5];spec=generate(f,m)
    episodes=[initial(spec,s)for s in ss]
    for o in episodes[1::2]:o['players'].reverse()
    initial_board=tuple(map(tuple,episodes[0]['objects']))
    assert not template.library.get(initial_board)
    k=kitchen(episodes[0])
    initial_z=[encode(k,o)for o in episodes]
    out=[];paths=[]
    for Policy in (Basic,mod.Team):
        submission.Team=Policy
        a,b=[session(template,ss,i)for i in (0,1)]
        zs=initial_z[:];obs=episodes
        scores=[0]*16;path=[];wall=[];cpu=[];times=[[]for _ in range(16)]
        for t in range(400):
            x=time.perf_counter();c=time.process_time()
            la=a.act_batch(obs)
            lb=b.act_batch(obs)
            cpu.append(time.process_time()-c);wall.append(time.perf_counter()-x)
            path.append(bytes(6*u+v for u,v in zip(la,lb)))
            for i,(u,v) in enumerate(zip(la,lb)):
                assert type(u)is int and type(v)is int and 0<=u<6 and 0<=v<6
                z,r=step(k,zs[i],u,v)
                assert z==a.sessions[i].expected==b.sessions[i].expected
                assert a.sessions[i].active and b.sessions[i].active
                zs[i]=z;scores[i]+=r;times[i].extend([t+1]*r)
            obs=[decode(k,z,t+1)for z in zs]
            if t<30 and mem()[2]>1150:raise RuntimeError(('memory threshold',m,t,mem()))
        paths.append(path)
        out.append(dict(score=scores,orders=times,digest=hashlib.sha256(b''.join(path)).hexdigest(),cpu=cpu[:30],wall=wall[:30],total=sum(cpu),peak=max(cpu),wallmax=max(wall)))
    first=[next((t for t,(a,b)in enumerate(zip(*paths)) if a[i]!=b[i]),400)for i in range(16)]
    gain=[x-y for x,y in zip(out[1]['score'],out[0]['score'])]
    assert min(gain)>=0
    row=dict(f=f,m=m,j=j,seeds=ss,initial=initial_z,base=out[0],new=out[1],gain=gain,first=first,mem=mem())
    if not holdout:
        path=WORK/'dev';path.mkdir(exist_ok=True)
        np.savez_compressed(path/f'{j}.npz',a=np.frombuffer(b''.join(paths[0]),np.uint8).reshape(400,16),b=np.frombuffer(b''.join(paths[1]),np.uint8).reshape(400,16))
    return row

if __name__=='__main__':
    module,which,start,n=sys.argv[1:]
    assert which in ('hold','dev')
    key=check()
    mod=importlib.import_module(module)
    base=submission.Agent(BASE)
    dst=WORK/f'{module}_{which}.json'
    data=json.loads(dst.read_text())if dst.exists()else dict(base=key,cases={})
    for j in range(int(start),int(start)+int(n)):
        if str(j)in data['cases']:continue
        clear();power()
        t=time.perf_counter()
        r=assess(base,mod,j,which=='hold')
        data['cases'][str(j)]=r
        dst.write_text(json.dumps(data,indent=1))
        print(j,r['f'],r['m'],sum(r['base']['score'])/16,sum(r['new']['score'])/16,'delta',sum(r['gain']),'first',min(r['first']),'cpu',round(r['base']['peak'],3),round(r['new']['peak'],3),'elapsed',round(time.perf_counter()-t,2),'mem',r['mem'],flush=True)

