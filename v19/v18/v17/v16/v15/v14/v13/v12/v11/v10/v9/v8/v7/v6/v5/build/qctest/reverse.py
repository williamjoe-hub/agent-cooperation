"""Start fresh interpreters and reverse episode order, then compare every action pair."""
import sys, pathlib
sys.path.insert(0,str(pathlib.Path(__file__).parent))
from check import exact,OUT,ProcessPoolExecutor,choose,kitchen,initial,encode,decode,step,hashlib,model,json,generate
def cold(item):
    f,seed=item["family"],item["seed"]
    m=generate(f,seed)
    obs=[initial(m,seed*17+i) for i in range(16)]
    for o in obs[1::2]:o["players"].reverse()
    k=kitchen(obs[0]);opt=choose(k.vector,model)
    traces=[]
    for o in reversed(obs):
        z=encode(k,o)
        team=exact.Team(opt)
        moves=[]
        for tick in range(400):
            act=team.pair(o)
            moves.extend(act)
            z,_=step(k,z,*act)
            o=decode(k,z,tick+1)
        traces.append(bytes(moves))
    digest=hashlib.sha256(b"".join(reversed(traces))).hexdigest()
    assert digest==item["sha256"]
    return dict(id=item["id"],paired_steps=6400,hash=digest)
if __name__=='__main__':
    rows=json.loads((OUT/'results.json').read_bytes())['tests']
    tests=[r for r in rows if r["id"] in ("multiroom-9203","bottleneck-13512","ring-9204","open-1000007","handoff-1000007","multiroom-2147483593")]
    assert len(tests)==6
    with ProcessPoolExecutor(2,max_tasks_per_child=1) as pool:
        checks=list(pool.map(cold,tests))
    (OUT/'reverse.json').write_text(json.dumps(checks,indent=2))
    print("pairs verified",sum(a["paired_steps"] for a in checks))

