"""Audit the selective trajectory cache and run a direct check without selective replay."""
from bench24 import *
import crossing24
def inspect(split):
    games=0;steps=0;latency=0.;changes=0;decisions=0;rows=0
    for j,who in jobs(split):
        m=make(j)
        k=kitchen(initial(m,0))
        for name in who:
            path=file(j,name,2,'crossing24',0)
            primary=load(path)
            ancestor=load(file(j,name,2,'v22',0))
            expected=load(file(j,name,2,'aisle24_5' if area(k) in (1,2,3) else 'v22',0))
            assert primary['scores']==expected['scores']
            assert primary['traces']==expected['traces'],(j,name)
            for ix,tr in enumerate(primary['traces']):
                i=ix//2
                record=crossing24.Log()
                start=400
                for t,row in enumerate(tr):
                    if not t or tr[t-1][9]:continue
                    tt=time.perf_counter()
                    a=crossing24.response(k,row[:6],i,400-t,record)
                    latency+=time.perf_counter()-tt
                    steps+=1
                    if a is not None:
                        assert a==row[6],(j,name,ix,t,row,a)
                        decisions+=1
                        start=min(start,t)
                    record.a=row[6]
                assert start==primary['starts'][ix],(j,name,ix,start,primary['starts'][ix])
                assert tr[:start]==ancestor['traces'][ix][:start]
                changes+=start<400
                games+=1
            rows+=1
    out=dict(split=split,conditions=rows,games=games,active_episodes=changes,checked_calls=steps,
             overridden=decisions,elapsed=latency,us_per_call=latency/steps*1e6)
    print(out,flush=True)
    purge(True)
    return out

def direct(j,who,n=2,versions=('v22','crossing24')):
    """Run V22-S and the proposed wrapper with normal public tables and all opening actions."""
    os.environ['FULL']='1'
    agent=Agent(S)
    m=make(j);k=kitchen(initial(m,0))
    print('normal load',memory(),flush=True)
    rows=[]
    for variant in versions:
        install(variant)
        oracle=load(file(j,who,n,variant,0))
        for i in (0,1):
            seeds=[15859630+100001*j+397*v for v in range(n)]
            obs=[initial(m,q)for q in seeds]
            for o in obs[1::2]:o['players'].reverse()
            ally=peer(j,who,[s+2-i for s in seeds],1-i)
            agent.reset([s+1+i for s in seeds],i)
            w=[encode(k,o)for o in obs]
            total=0.;peak=0.
            for t in range(400):
                tt=time.perf_counter()
                a=agent.act_batch(obs)
                dt=time.perf_counter()-tt
                total+=dt
                peak=max(peak,dt)
                b=ally(obs)
                for v,z in enumerate(w):
                    rec=oracle['traces'][i*n+v][t]
                    assert z==rec[:6] and a[v]==rec[6] and b[v]==rec[7], (j,who,variant,i,v,t)
                    w[v],r=step(k,z,*((int(b[v]),int(a[v])) if i else(int(a[v]),int(b[v]))))
                    obs[v]=decode(k,w[v],t+1)
                    assert r==rec[8]
                    assert agent.sessions[v].config22 is None
                if t in (35,155,265)and memory()[-1]>525:purge()
            row=dict(j=j,peer=who,version=variant,role=i,orders=oracle['scores'][i*n:i*n+n],
                     batch=n,ours=total,peak_call=peak,memory=memory())
            print(row,flush=True)
            rows.append(row)
            if memory()[-1]>500:purge()
    return rows

if __name__=='__main__':
    if sys.argv[1]=='normal':
        j=int(sys.argv[2]);who=sys.argv[3]
        data=direct(j,who)
        path=D/f'normal-{j}-{who}.json'
    else:
        data=[inspect(split)for split in ('fit','test')]
        path=D/'verify-crossing24.json'
    path.write_text(json.dumps(data,indent=1))

