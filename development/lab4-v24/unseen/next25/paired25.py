if __name__=='__main__':
    import resource25
    resource25.wait()
"""Repeated paired rollouts of a final responder started from a stored, unchanged prefix."""
from pathlib import Path
import os,sys,importlib,time,json,hashlib
D=Path(__file__).resolve().parent
U=D.parent
sys.path.insert(0,str(U))
import bench
from bench import np,core,read,write,decode,encode,step,initial,mem,free_virtual,purge,train_peer,peer,fast_greedy,RULES,BC,TEST,trial,layout,FAMS
from metrics import score
sys.path.insert(0,str(D))

OUT=D/'data'
OUT.mkdir(exist_ok=True)
def name_for(j,group):
    if group.startswith('alt'):return BC[(j+j//8*3+int(group[3:]))%len(BC)]
    return {'bc':BC[(j+j//8*3)%len(BC)],'test':TEST[(j+j//12*5)%len(TEST)],'rule':RULES[j%3]}.get(group,group)
def getfile(j,name,n,var):
    p=trial(j,name,n,var)
    if p.exists():return p
    return OUT/f'{j}-{name}-{n}-{var}.dat'
def load(j,name,n,var):
    p=getfile(j,name,n,var)
    if var=='united24' and not p.exists() and j<48 and name in RULES:
        p=trial(j,name,n,'freight24')
    return read(p)
def report(data,base,var,groups):
    summary=score(data)
    by={}
    for key in ('family','role','peer','pool'):
        by[key]={k:score([x for x in data if x[key]==k])for k in sorted({x[key]for x in data})}
    return dict(baseline=base,variant=var,total=summary,groups=by,rows=data)
def compare(a,b,group):
    assert a['j']==b['j'] and a['m']==b['m'] and a['name']==b['name'] and a['n']==b['n']
    rows=[]
    j=a['j']
    n=a['n']
    for v,(l,r) in enumerate(zip(a['traces'],b['traces'])):
        assert len(l)==len(r)==400
        assert l[0][:6]==r[0][:6]
        assert a['scores'][v]==sum(x[8]for x in l)
        assert b['scores'][v]==sum(x[8]for x in r)
        assert all(type(x[6])is int and 0<=x[6]<6 for x in r)
        change=next((t for t,(x,y)in enumerate(zip(l,r))if x[6]!=y[6]),None)
        turn=next((t for t,x in enumerate(r)if x[10]),None)
        if change is not None:assert all(x[:10]==y[:10]for x,y in zip(l[:change],r[:change]))
        rows.append(dict(j=j,family=FAMS[j%4],seed=6052991+1973*j,peer=a['name'],pool=group,role=v//n,episode=v%n,base=a['scores'][v],score=b['scores'][v],used=r[-1][10],first_change=change,onset=turn))
    return rows

def run(j,name,n,ref,var,override=False):
    p=OUT/f'{j}-{name}-{n}-{var}.dat'
    if p.exists()and not override:return read(p)
    mod,_,mode=var.partition('-')
    module=importlib.import_module(mod)
    module.MODE=int(mode or 0)
    rec=load(j,name,n,ref)
    m=layout(j)
    assert m==rec['m']
    k=core.kitchen(initial(m,0))
    scores=[];traces=[]
    elapsed=cost=peak=0.;total=time.perf_counter()
    for i in range(2):
        rs=[module.History()for v in range(n)]
        baseline=rec['traces'][i*n:(i+1)*n]
        seeds=[9035707+299932*j+1999*v for v in range(n)]
        obs=[initial(m,s)for s in seeds]
        for o in obs[1::2]:o['players'].reverse()
        zs=[encode(k,o)for o in obs]
        if name in ('adjusted','fixed','decisive','broad'):
            assert (U/'actors'/f'map{j}.json').exists()
            ally=train_peer(j,name,[x+2-i for x in seeds],1-i)
        else:
            ally=peer(name);ally.reset([x+2-i for x in seeds],1-i)
        tr=[[]for _ in seeds];cnt=[0]*n;used=[0]*n;diverged=[False]*n
        for t in range(400):
            acts=[]
            before=time.perf_counter()
            for v,r in enumerate(rs):
                old=baseline[v][t]
                a=None
                if not old[9] and t and not baseline[v][t-1][9]:
                    a=module.attempt(k,zs[v],i,r,400-t)
                if a is None:
                    assert not diverged[v],(j,name,i,v,t,rs[v])
                    a=old[6]
                else:
                    used[v]+=1
                assert type(a)is int and 0<=a<6
                if not diverged[v]:
                    assert old[:6]==zs[v]
                r.a=a
                acts.append(a)
            dt=time.perf_counter()-before
            peak=max(peak,dt)
            cost+=dt
            if name in RULES and os.getenv('FAST'):
                other=[fast_greedy(k,z,1-i,name,rng)for z,rng in zip(zs,ally.rng)]
            else:other=ally.act_batch(obs)
            for v,(a,b)in enumerate(zip(acts,other)):
                b=int(b)
                old=baseline[v][t]
                if not diverged[v]:assert b==old[7],(j,name,v,t,a,b,old)
                z=zs[v]
                zs[v],val=step(k,z,*((b,a)if i else(a,b)))
                diverged[v]|=a!=old[6]
                tr[v].append(z+(a,b,val,old[9],used[v]))
                cnt[v]+=val
                obs[v]=decode(k,zs[v],t+1)
        scores.extend(cnt)
        traces.extend(tr)
    data=dict(j=j,name=name,n=n,var=var,m=m,scores=scores,traces=traces,elapsed=time.perf_counter()-total,cost=cost,peak=peak,ref=ref)
    write(p,data)
    return data

def ranges(field):
    out=[]
    for group in field.split(','):
        if ':' in group:out.extend(range(*map(int,group.split(':'))))
        else:out.append(int(group))
    return out
def main():
    where,groups,n,ref,names=sys.argv[1:6]
    n=int(n)
    rows={var:[]for var in names.split(',')}
    begin=time.perf_counter()
    for j in ranges(where):
        for group in groups.split(','):
            name=name_for(j,group)
            a=load(j,name,n,ref)
            for var in rows:
                if os.getenv('SUMMARY'):b=load(j,name,n,var)
                else:b=run(j,name,n,ref,var,override=bool(os.getenv('FORCE')))
                rows[var].extend(compare(a,b,group))
                print(j,FAMS[j%4],name,var,a['scores'],b['scores'],[x[-1][10]for x in b['traces']],round(b['cost'],2),round(b['peak'],3), mem()[-1],round(time.perf_counter()-begin,1),flush=True)
                if mem()[-1]>480 or free_virtual()<1200:purge()
        if j%4==3:purge()
    for var,data in rows.items():
        rep=report(data,ref,var,groups)
        suffix=(where+'-'+groups).replace(':','_').replace(',','_')
        p=D/f'compare-{ref}-{var}-{n}-{suffix}.json'
        p.write_text(json.dumps(rep,indent=1),encoding='utf8')
        print(var, rep['total'],flush=True)
        for key,values in rep['groups']['family'].items():
            print(key,values['orders'],values['win_draw_loss'],values['zeroes'],flush=True)
if __name__=='__main__':main()



