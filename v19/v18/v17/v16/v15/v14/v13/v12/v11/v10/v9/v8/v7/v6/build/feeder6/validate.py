"""Fresh paired checks of the selected supply change: no skip of Agent calls."""
from run import HERE,ROOT,BASE,agents,initial,encode,decode,step,kitchen,responder,greedy,generate,Partner
from run import json,time,np,hatch,ProcessPoolExecutor,hashlib
import relief
from statistics import mean
import argparse

def pair(task):
    tag,seed,n,start=task
    a,mlp,noisy=agents()
    spec=json.loads((BASE/'public-maps.json').read_bytes())[seed] if seed in (2,8) else generate('handoff',seed)
    outcome=[]
    for j in range(n):
        x=start+64*seed+j
        who=Partner(tag) if tag in ('rush','team') else noisy if tag=='noisy' else mlp if tag=='neural' else None
        row=dict(layout=spec['id'],n=j,seed=x,partner=tag)
        for label,fn in [('old',hatch.provision),('new',relief.provision)]:
            responder.provision=fn
            o=initial(spec,x)
            if j%2:o['players'].reverse()
            k=kitchen(o); z=encode(k,o)
            side=int(z[0] not in k.feed)
            a.reset([x+199],side)
            if who:who.reset([x+800],1-side)
            rng=np.random.default_rng(x+800)
            count=0
            for t in range(400):
                u=a.act_batch([o])[0]
                b=who.act_batch([o])[0] if who else int(rng.integers(6)) if tag=='random' else greedy(o,1-side,rng,tag)
                z,r=step(k,z,*((b,u) if side else (u,b)))
                count+=r
                o=decode(k,z,t+1)
            row[label]=count
            row['side']=side
            if label=='new':row['trigger']=getattr(a.sessions[0].response,'relief',False)
        outcome.append(row)
    print(tag,seed,sum(r['old'] for r in outcome),sum(r['new'] for r in outcome),flush=True)
    return outcome

def summ(rs):
    return dict(n=len(rs),old=mean(r['old'] for r in rs),new=mean(r['new'] for r in rs),
                old_zero=sum(r['old']==0 for r in rs),new_zero=sum(r['new']==0 for r in rs),
                win=sum(r['new']>r['old'] for r in rs),loss=sum(r['new']<r['old'] for r in rs),
                triggered=sum(r['trigger'] for r in rs))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tags',nargs='+',default=['neural','rush','team'])
    p.add_argument('--span',type=int,nargs=2,default=[61124,61140])
    p.add_argument('--n',type=int,default=4)
    p.add_argument('--out',default='validate')
    p.add_argument('--offset',type=int,default=402013)
    args=p.parse_args()
    todo=[(tag,seed,args.n,args.offset) for tag in args.tags for seed in [8,*range(*args.span)]]
    t=time.perf_counter()
    rs=[]
    with ProcessPoolExecutor(3) as pool:
        for result in pool.map(pair,todo):
            rs.extend(result)
            if result[0]['layout'].endswith(str(args.span[1]-1)):
                print('summary',result[0]['partner'],summ([r for r in rs if r['partner']==result[0]['partner']]),flush=True)
    summary={tag:summ([r for r in rs if r['partner']==tag])for tag in args.tags}
    for key,val in summary.items():print(key,val)
    d=dict(hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'run.py',HERE/'validate.py',HERE/'relief.py',BASE/'src/hatch.py',ROOT/'build/zoo6/partner6.py']},config=vars(args),summary=summary,rows=rs,seconds=time.perf_counter()-t)
    (HERE/(args.out+'.json')).write_text(json.dumps(d,indent=2),encoding='utf8')
