"""Offline paired self-play on two compact resets, both from the same public board.
Run python -E -B build/replay7.py from the V7 reproduction directory.
No training or JAX is performed. Logs are written only to build/replay7.json.
"""
import os,sys,json,hashlib
from pathlib import Path
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
D=Path(__file__).resolve().parent
R=D.parent
ROOTS=(R/"v6",R)
SEEDS=(971120,971122)
SPEC=next(m for m in json.loads((R/"public-maps.json").read_bytes()) if m["id"]=="known-bottleneck")
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def fingerprint(root):
    files=dict(x.split() for x in (root/"logs/manifest.txt").read_text(encoding="utf-8-sig").splitlines())
    archive=files.pop("oj.zip")
    if (root/"oj.zip").exists():
        assert sha(root/"oj.zip")==archive
    assert all(sha(root/"src"/n)==h for n,h in files.items())
    return files,archive

def run(root):
    files,archive=fingerprint(root)
    modules={n[:-3] for n in files if n.endswith(".py")}
    src=root/"src"
    assert modules.isdisjoint(sys.modules)
    sys.path.insert(0,str(src))
    try:
        from submission import Agent
        from dynamics import initial, step, encode, decode
        from core import kitchen
        actors=[Agent(src),Agent(src)]
        results=[]
        for seed in SEEDS:
            obs=initial(SPEC,seed)
            k=kitchen(obs)
            z=encode(k,obs)
            for role,actor in enumerate(actors):actor.reset([seed+100*(1+role)],role)
            events=[];frames=[];totals=0;deliveries=[];stash={};transfers=[]
            def xy(c):
                return [c%k.w,c//k.w]
            for t in range(401):
                if t<400:
                    a=[p.act_batch([obs])[0] for p in actors]
                    assert all(type(v) is int and 0<=v<6 for v in a)
                    u,r=step(k,z,*a)
                else:
                    a=[None,None];u=z;r=0
                people=[]
                made=0
                for i in (0,1):
                    hand=z[2+i]
                    x,y=xy(z[i]//4)
                    block=a[i] in (0,1,2,3) and k.moves[z[i]][a[i]]//4!=z[i]//4 and u[i]//4==z[i]//4
                    people.append(dict(x=x,y=y,dir=z[i]%4,item=hand,a=a[i],block=block))
                    if a[i]==5 and hand!=u[2+i]:
                        c=z[i]//4+(-k.w,k.w,1,-1)[z[i]%4]
                        if c in k.goals:
                            assert hand==9 and u[2+i]==1
                            made+=1
                            deliveries.append(t)
                        elif c in k.counters:
                            if hand==1:
                                v,j,when=stash.pop(c)
                                assert u[2+i]==v
                                if j!=i:
                                    transfers.append(dict(cell=xy(c),item=v,drop=when,take=t,giver=j,receiver=i))
                            else:
                                assert c not in stash and u[2+i]==1
                                stash[c]=(hand,i,t)
                assert made==r and {c:v[0] for c,v in stash.items()}==dict(u[5])
                frames.append(dict(p=people,pots=list(z[4]),loose=[[*xy(c),q] for c,q in z[5]],orders=totals,gain=r))
                totals+=r
                z=u
                if t<400:
                    obs=decode(k,z,t+1)
                    assert encode(k,obs)==z
            assert totals==len(deliveries) and frames[-1]["orders"]==totals
            assert all(s.sessions[0].active for s in actors)
            results.append(dict(name=SPEC["id"],grid=SPEC["grid"],pots=[xy(c) for c in k.pots],
                             seed=seed,total=totals,deliveries=deliveries,frames=frames,transfers=transfers,
                             archive=archive))
            print(root.name, seed, totals,deliveries[-1]+1,[d for d in transfers if d["item"]==5],flush=True)
        assert fingerprint(root)==(files,archive)
        return results
    finally:
        sys.path.pop(0)
        for n in modules:
            if n in sys.modules:
                assert Path(sys.modules[n].__file__).resolve().parent==src
                del sys.modules[n]

def render(cases):
    template=(D/"replay7.template.html").read_text(encoding="utf-8-sig")
    assert template.count("/*CASES*/")==1
    data=json.dumps(cases,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
    (R/"compare.html").write_bytes(template.replace("/*CASES*/",data).encode("utf8"))

def main():
    pairs=list(zip(*(run(r) for r in ROOTS),strict=True))
    cases=[]
    for i,(a,b) in enumerate(pairs):
        for key in ("name","seed","grid","pots"):assert a[key]==b[key]
        assert (a["total"],b["total"]) in ((13,14),(14,14))
        assert a["total"]==13+i and b["deliveries"][-1]+1==(399,394)[i]
        assert any(x["item"]==5 for x in b["transfers"])
        assert not any(x["item"]==5 for x in a["transfers"])
        def init(f):return [(p["x"],p["y"],p["dir"],p["item"]) for p in f["frames"][0]["p"]]
        assert init(a)==init(b)
        cases.append(dict(scenes=[a,b],delta=b["total"]-a["total"]))
    audit=dict(spec=SPEC,compact_reset_seeds=SEEDS,swapped=False,policy_seed_offsets=[100,200],
               horizon=400,source="src/dynamics.py compact",script_sha=sha(Path(__file__)),
               cases=[[{**{k:v for k,v in sc.items() if k not in ("grid","frames")},
                        "first_frame":sc["frames"][0],"timeline_sha":hashlib.sha256(json.dumps(sc["frames"]).encode()).hexdigest()}
                       for sc in case["scenes"]] for case in cases])
    (D/"replay7.json").write_bytes(json.dumps(audit,indent=2).encode())
    render(cases)

if __name__=="__main__":main()
