"""Local synchronized cross-play viewer. Run python -E -B build/replay8/replay8.py."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,os,json,hashlib,zipfile
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
D=Path(__file__).resolve().parent
R=D.parents[1]
V=(R/'v7' if (R/'v7').is_dir() else R.parent/'lab4-v7')/'v6'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def simulate(label):
    root=R/label if label=="base" else R/"refined/src"
    arc=root/'oj.zip' if label=='base' else R/'refined/oj.zip'
    with zipfile.ZipFile(arc) as z:
        assert all(z.read(n)==(root/n).read_bytes() for n in z.namelist())
    sys.path[:0]=[str(root),str(V/'src')]
    from submission import Agent
    from core import kitchen
    from dynamics import initial,encode,decode,step
    from neural_partner import Neural
    assert Path(sys.modules['submission'].__file__).resolve().parent==root
    assert all(sha(root/name)==sha(V/'src'/name) for name in ('core.py','dynamics.py'))
    specs=json.loads((R/'public-maps.json').read_bytes())
    agent=Agent(root)
    partner=Neural(V)
    results=[]
    for idx in (2,7):
        m=specs[idx]
        seeds=[8210900+idx*100+s for s in range(12)]
        agent.reset([x+101 for x in seeds],0)
        partner.reset([x+201 for x in seeds],1)
        obs=[initial(m,x) for x in seeds]
        k=kitchen(obs[0])
        def xy(c):return [c%k.w,c//k.w]
        states=[encode(k,o) for o in obs]
        scenes=[dict(grid=m['grid'],name=m['id'],seed=s,pots=[xy(c) for c in k.pots],frames=[],deliveries=[],transfers=[],total=0,archive=sha(arc)) for s in seeds]
        stash=[{} for _ in seeds]
        for t in range(401):
            a,b=(actor.act_batch(obs) for actor in (agent,partner)) if t<400 else ([None]*len(obs),[None]*len(obs))
            for j,sc in enumerate(scenes):
                z=states[j]
                acts=(a[j],b[j])
                u,r=step(k,z,*acts) if t<400 else (z,0)
                players=[];made=0
                for i,x in enumerate(acts):
                    h=z[2+i]
                    c=z[i]//4
                    block=x in range(4) and k.moves[z[i]][x]//4!=c and u[i]//4==c
                    players.append(dict(x=c%k.w,y=c//k.w,dir=z[i]%4,item=h,a=x,block=block))
                    if x==5 and h!=u[2+i]:
                        v=c+(-k.w,k.w,1,-1)[z[i]%4]
                        if v in k.goals:
                            assert h==9 and u[2+i]==1
                            sc['deliveries'].append(t);made+=1
                        elif v in k.counters:
                            if h==1:
                                held,who,when=stash[j].pop(v)
                                assert held==u[2+i]
                                if who!=i:sc['transfers'].append(dict(cell=xy(v),item=held,giver=who,receiver=i,drop=when,take=t))
                            else:
                                assert v not in stash[j]
                                stash[j][v]=(h,i,t)
                assert r==made and {c:d[0] for c,d in stash[j].items()}==dict(u[5])
                sc['frames'].append(dict(p=players,pots=list(z[4]),loose=[[*xy(c),h] for c,h in z[5]],orders=sc['total'],gain=r))
                sc['total']+=r
                states[j]=u
                if t<400:
                    obs[j]=decode(k,u,t+1)
                    assert encode(k,obs[j])==u
        for sc in scenes:assert len(sc['frames'])==401 and sc['total']==len(sc['deliveries'])==sc['frames'][-1]['orders']
        print(label,m['id'],[sc['total'] for sc in scenes],flush=True)
        results.append(scenes)
    return results
def main():
    with ProcessPoolExecutor(2) as pool:
        base,new=pool.map(simulate,['base','src'])
    data=[];summary=[]
    for idx,(left,right) in enumerate(zip(base,new,strict=True)):
        diffs=[b['total']-a['total'] for a,b in zip(left,right,strict=True)]
        j=diffs.index((min if idx and min(diffs)<0 else max)(diffs))
        a,b=left[j],right[j]
        assert a['seed']==b['seed'] and a['grid']==b['grid']
        d=next(t for t,(x,y) in enumerate(zip(a['frames'],b['frames'])) if x['p'][0]['a']!=y['p'][0]['a'])
        assert a['frames'][:d]==b['frames'][:d]
        pair=dict(scenes=[a,b],delta=diffs[j],diverge=d)
        data.append(pair)
        summary.append(dict(name=a['name'],draws=[(s['seed'],s['total'],r['total']) for s,r in zip(left,right)],selected=j,seed=a['seed'],diverge=d,orders=[a['total'],b['total']],archives=[a['archive'],b['archive']],timeline=hashlib.sha256(json.dumps(pair).encode()).hexdigest()))
        print(a['name'],a['seed'],a['total'],b['total'],d,flush=True)
    result=dict(pairs=summary,role=0,offsets=[101,201],partner='neural',weights=sha(V/'logs/neural_partner.npz'),source=sha(Path(__file__)),template=sha(D/'template.html'))
    (D/'cases.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    template=(D/'template.html').read_text(encoding='utf-8-sig')
    assert template.count('/*CASES*/')==1
    (R/'compare.html').write_bytes(template.replace('/*CASES*/',json.dumps(data,separators=(',',':')).replace('<',r'\u003c')).encode('utf8'))
if __name__=='__main__':main()
