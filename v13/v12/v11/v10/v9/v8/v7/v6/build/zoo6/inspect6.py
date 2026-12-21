"""Re-run the three zero-order records in the local V5 probe."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from probe6 import HERE,loaded,Partner,generate,initial,kitchen,encode,decode,step,Counter,json


def inspect(name):
    spec=generate("multiroom",61310)
    seeds=list(range(3201400,3201404))
    agent=loaded()
    partner=Partner(name)
    agent.reset([s+30 for s in seeds],0)
    partner.reset([s+60 for s in seeds],1)
    obs=[initial(spec,s) for s in seeds]
    for o in obs[1::2]:
        o['players'].reverse()
    k=kitchen(obs[0])
    states=[encode(k,o) for o in obs]
    totals=[0]*4
    traces=[[] for _ in seeds]
    for t in range(400):
        acts=agent.act_batch(obs)
        others=partner.act_batch(obs)
        for i,(z,a,b) in enumerate(zip(states,acts,others)):
            v,r=step(k,z,a,b)
            totals[i]+=r
            traces[i].append((z,a,b,z==v))
            states[i]=v
            obs[i]=decode(k,v,t+1)
    expected=next(row for row in json.loads((HERE/"probe.json").read_bytes())["results"]
                  if row["name"]==name and row["role"]==0 and row["map"]==spec["id"])
    assert totals==[s["orders"] for s in expected["stats"]]
    for i,total in enumerate(totals):
        if total:continue
        trace=traces[i]
        print(name,i)
        print("X,Y,DIR")
        for rec,freq in Counter(trace).most_common(5):
            z,a,b,same=rec
            print(freq,[(p//4%k.w,p//4//k.w,p%4) for p in z[:2]],z[2:],a,b,same,trace.index(rec))
        print("final state",trace[-1])
        print("events", [(t,z[2:4]) for t,(z,*_) in enumerate(trace) if t==0 or z[2:4]!=trace[t-1][0][2:4]][-16:])


if __name__=="__main__":
    print("\n".join(generate("multiroom",61310)["grid"]))
    for name in ("team","rush"):
        inspect(name)
