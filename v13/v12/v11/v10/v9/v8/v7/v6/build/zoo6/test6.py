"""Development-only pool check in the compact local simulator."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from partner6 import Partner,HERE,ROOT,kitchen,encode,np
from train6 import sha
from arena.maps import FAMILIES, generate
from dynamics import initial,step,decode
from concurrent.futures import ProcessPoolExecutor
import json,time
from statistics import mean


def play(job):
    index, spec, names=job
    n=8
    seeds=[9020000+index*1000+i for i in range(n)]
    obs=[initial(spec,s) for s in seeds]
    for o in obs[1::2]:
        o['players'].reverse()
    k=kitchen(obs[0])
    states=[encode(k,o) for o in obs]
    players=[Partner(name) for name in names]
    for role,actor in enumerate(players):
        actor.reset([s+(role+1)*100 for s in seeds],role)
    scores=[0]*n
    for t in range(400):
        actions=[a.act_batch(obs) for a in players]
        assert all(type(a) is int and 0<=a<6 for arr in actions for a in arr)
        for i in range(n):
            states[i],r=step(k,states[i],actions[0][i],actions[1][i])
            scores[i]+=r
            obs[i]=decode(k,states[i],t+1)
    return dict(map=spec['id'],family=spec['family'],players=names,env_seeds=seeds,
                orders=scores,zero=scores.count(0),mean=mean(scores))


def verify():
    for name in ("rush","team","hold"):
        metadata=json.loads((HERE/(name+'.json')).read_bytes())
        for item,h in metadata['sha256'].items():
            assert sha(ROOT/item)==h,item
    for name in ("rush","team"):
        spec=json.loads((ROOT/'public-maps.json').read_bytes())[8]
        observations=[initial(spec,s) for s in range(42,50)]
        agent=Partner(name)
        def collect():
            agent.reset(range(42,50),0)
            return [agent.act_batch(observations) for _ in range(16)]
        expected=collect()
        assert expected==collect()
        for i in range(8):
            agent.reset([42+i],0)
            assert [agent.act_batch([observations[i]])[0] for _ in range(16)]==[r[i] for r in expected]


if __name__=='__main__':
    verify()
    start=time.perf_counter()
    public=json.loads((ROOT/'public-maps.json').read_bytes())
    new=[generate(f,s) for f in FAMILIES for s in (61301,61302)]
    layouts=public+new
    pairings=[('rush','rush'),('team','team'),('rush','team'),('team','rush')]
    tasks=[(i,spec,names) for i,spec in enumerate(layouts) for names in pairings]
    with ProcessPoolExecutor(3) as pool:
        rows=list(pool.map(play,tasks))
    summary={}
    for label,split in [('public',public),('generated',new)]:
        summary[label]={}
        for pair in pairings:
            subset=[r for r in rows if r['map'] in [m['id'] for m in split] and r['players']==pair]
            by_family={f:mean(r["mean"] for r in subset if r["family"]==f) for f in FAMILIES}
            entry=dict(by_family=by_family,score=mean(by_family.values()),zero=sum(r['zero'] for r in subset),
                       episodes=sum(len(r['orders']) for r in subset))
            summary[label]['-'.join(pair)]=entry
            print(label, pair, entry, flush=True)
    files=[HERE/'test6.py',HERE/'rush.npz',HERE/'team.npz',HERE/'partner6.py',ROOT/'src/arena/maps.py']
    result=dict(layouts=layouts,rows=rows,summary=summary,seconds=time.perf_counter()-start,
                sha256={p.relative_to(ROOT).as_posix():sha(p) for p in files})
    (HERE/'development.json').write_text(json.dumps(result,indent=2),encoding='utf8')
