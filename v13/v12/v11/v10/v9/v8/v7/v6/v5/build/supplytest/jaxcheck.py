"""Fresh JAX episodes for the post-delivery supply rule. Never writes the policy."""
from pathlib import Path
import sys
import time
from statistics import mean
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from blind import h, ev, read_json, write_json, generate
import numpy as np


def run(job):
    idx, spec, hashes = job
    assert h.fingerprint(h.SRC) == hashes
    from arena.engine import Engine
    sys.path.insert(0, str(h.V3))
    from neural_partner import Neural
    for name in ("core", "dynamics"):
        assert Path(sys.modules[name].__file__).resolve().parent == h.V3
        del sys.modules[name]
    sys.path[0] = str(HERE)
    import guard
    from guard import check
    check.mode, check.limit = "pot", 10
    assert Path(check.responder.__file__).resolve().parent == h.SRC
    original = check.hatch.provision

    def build(row, side):
        seeds = row[f"seeds{side}"].copy()
        if row["role"] == side:
            agent = check.Agent(h.SRC)
            agent.reset(seeds, side)

            def call(obs):
                check.responder.provision = original if row["variant"] == "v5" else guard.delivered_first
                return agent.act_batch(obs)
            return call
        if row["partner"] == "neural":
            partner = Neural(ROOT, h.TEMP, h.NOISE)
            partner.reset(seeds, side)
            return partner.act_batch
        rngs = [np.random.default_rng(s) for s in seeds]
        return lambda obs: [ev.greedy(o, side, r, row["partner"]) for o, r in zip(obs, rngs)]

    ev.make_actor = build
    cfg = ev.seed_config(1100+idx, spec)
    rows = [
        dict(map=spec["id"], policy="final", role=role, variant=variant, partner=partner, **cfg)
        for partner in ("neural", "balanced", "delivery", "patient")
        for role in (0, 1) for variant in ("v5", "guard10")
    ]
    ev.rollout(Engine(spec), rows)
    assert h.fingerprint(h.SRC) == hashes
    print(idx, spec["id"], [round(row["mean"], 2) for row in rows[:4]], flush=True)
    return rows


def summarize(rows, partner):
    grouped = [[v for row in rows if row["variant"] == tag and row["partner"] == partner
                for v in row["orders"]] for tag in ("v5", "guard10")]
    a, b = grouped
    d = [v-u for u,v in zip(a,b,strict=True)]
    assert [v == 0 for v in a] == [v == 0 for v in b]
    return dict(n=len(a), v5=mean(a), candidate=mean(b), delta=mean(d), zero_each=a.count(0),
                wins=sum(x>0 for x in d), losses=sum(x<0 for x in d), ties=d.count(0))


if __name__ == "__main__":
    t = time.perf_counter()
    public = read_json(ROOT/"public-maps.json")
    specs = [public[2], public[8]] + [generate("handoff", s) for s in range(59801, 59811)]
    assert len({tuple(spec["grid"]) for spec in specs}) == len(specs)
    hashes = h.fingerprint(h.SRC)
    scripts = {n: ev.sha(HERE/n) for n in ["check.py","guard.py","jaxcheck.py"]}
    with h.mp.get_context("spawn").Pool(6, maxtasksperchild=1) as pool:
        cells = pool.map(run, [(j,s,hashes) for j,s in enumerate(specs)], chunksize=1)
    results = {}
    for key, group in [("known",cells[:2]),("new",cells[2:])]:
        results[key] = {p:summarize(sum(group,[]),p) for p in ["neural","balanced","delivery","patient"]}
        print(key,results[key])
    write_json(HERE / "jax.json", dict(sha256=hashes, scripts=scripts, maps=specs,
                seconds=time.perf_counter()-t, summary=results, rows=sum(cells,[])))
