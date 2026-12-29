"""Replay two development cases locally. Run python -E -B build/replay9/replay9.py."""
from pathlib import Path
from multiprocessing import get_context
import sys, os, json, hashlib, zipfile
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

D = Path(__file__).resolve().parent
R = D.parents[1]
V8 = R / "v8" if (R / "v8").is_dir() else R.parent / "lab4-v8"
V6 = V8 / "v7/v6" if (V8 / "v7/v6").is_dir() else R.parent / "lab4-v7/v6"
SPECS = (
    (2, "direct", 23900100, True),
    (4, "neural", 156108812, False),
)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def peer_path(name):
    if name == "direct":
        return V8 / "build/repeat/direct.npz"
    return V6 / "logs/neural_partner.npz"


def partner(name):
    from neural_partner import Neural
    if name == "neural":
        return Neural(V6)
    weights = peer_path(name)
    meta = json.loads(weights.with_suffix(".json").read_bytes())
    assert sha(weights) == meta["weights"]
    cfg = meta["config"]
    return Neural(weights, cfg["temperature"], cfg["noise"])


def preview_hooks():
    """Use two development patches before the final archive is frozen."""
    sys.path.extend([str(R / "build/pair9"), str(R / "build/lane9")])
    import ring9, switch9, relay_handoff
    from responder import Responder
    original = Responder.policy
    legacy = relay_handoff.response

    def reactive(a, z, rem):
        via = ring9.recommend(a, z, rem)
        return original(a, z, rem) if via is None else via

    def transfer(ep, z, rem):
        via = switch9.response(ep, z, rem)
        return legacy(ep, z, rem) if via is None else via

    Responder.policy = reactive
    relay_handoff.response = transfer


def simulate(job):
    label, preview = job
    root = R / label
    arc = (R / "base/oj.zip") if label == "base" else R / "oj.zip"
    local_preview = label == "src" and preview
    if local_preview:
        root = R / "base"
    else:
        with zipfile.ZipFile(arc) as z:
            assert all(z.read(n) == (root / n).read_bytes() for n in z.namelist())
    sys.path[:0] = [str(root), str(V6 / "src")]
    from submission import Agent
    from core import kitchen
    from dynamics import initial, encode, decode, step
    assert Path(sys.modules["submission"].__file__).resolve().parent == root
    for module in ("core.py", "dynamics.py"):
        assert sha(root / module) == sha(R / "base" / module)
    if local_preview:
        preview_hooks()
    specs = json.loads((R / "public-maps.json").read_bytes())
    agent = Agent(root)
    results = []
    for idx, name, seed, reverse in SPECS:
        m = specs[idx]
        seeds = list(range(seed, seed + 12))
        mate = partner(name)
        agent.reset([x+101 for x in seeds], 0)
        mate.reset([x+201 for x in seeds], 1)
        obs = [initial(m, x) for x in seeds]
        if reverse:
            for o in obs:
                o["players"].reverse()
        k = kitchen(obs[0])
        def xy(c):
            return [c % k.w, c // k.w]
        states = [encode(k, o) for o in obs]
        if idx == 2:
            assert all(z[0] not in k.feed and z[1] in k.feed for z in states)
        signature = "preview" if local_preview else sha(arc)
        scenes = [dict(grid=m["grid"], name=m["id"], partner=name, seed=s,
                       pots=[xy(c) for c in k.pots], frames=[], deliveries=[],
                       transfers=[], total=0, archive=signature) for s in seeds]
        stash = [{} for _ in seeds]

        for t in range(401):
            a,b=(actor.act_batch(obs) for actor in (agent,mate)) if t<400 else ([None]*len(obs),[None]*len(obs))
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
    preview = "--preview" in sys.argv[1:]
    # One fresh interpreter per policy keeps modules and deterministic caches apart.
    with get_context("spawn").Pool(2, maxtasksperchild=1) as pool:
        base, new = pool.map(simulate, [("base", preview), ("src", preview)])
    data = []
    summary = []
    for idx, (left, right) in enumerate(zip(base, new, strict=True)):
        diffs = [b["total"] - a["total"] for a, b in zip(left, right, strict=True)]
        delta = (min if idx else max)(diffs)
        assert (delta < 0 if idx else delta > 0), (idx, diffs)
        selected = diffs.index(delta)
        a, b = left[selected], right[selected]
        assert a["seed"] == b["seed"] and a["grid"] == b["grid"]
        d = next(t for t, (x, y) in enumerate(zip(a["frames"], b["frames"]))
                 if x["p"][0]["a"] != y["p"][0]["a"])
        assert a["frames"][:d] == b["frames"][:d]
        assert a["frames"][d]["p"][1]["a"] == b["frames"][d]["p"][1]["a"]
        pair = dict(scenes=[a, b], delta=delta, diverge=d, preview=preview)
        data.append(pair)
        summary.append(dict(name=a["name"], partner=a["partner"],
                            weights=sha(peer_path(a["partner"])),
                            reverse_start=SPECS[idx][-1],
                            draws=[(s["seed"], s["total"], r["total"])
                                   for s, r in zip(left, right)],
                            selected=selected, seed=a["seed"], diverge=d,
                            orders=[a["total"], b["total"]], archives=[a["archive"], b["archive"]],
                            timeline=hashlib.sha256(json.dumps(pair).encode()).hexdigest()))
        print(a["name"], a["partner"], a["seed"], a["total"], b["total"], d, flush=True)
    result = dict(pairs=summary, role=0, offsets=[101,201], preview=preview,
                  source=sha(Path(__file__)), template=sha(D/"template.html"))
    (D/"cases.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    template = (D/"template.html").read_text(encoding="utf-8-sig")
    assert template.count("/*CASES*/") == 1
    payload = json.dumps(data, separators=(",",":")).replace("<",r"\u003c")
    (R/"compare.html").write_bytes(template.replace("/*CASES*/",payload).encode("utf8"))


if __name__ == "__main__":
    main()
