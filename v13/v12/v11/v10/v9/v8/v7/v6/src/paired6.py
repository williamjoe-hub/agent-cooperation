"""Generate the offline comparison of the largest win and loss against Neural.

Run python -E -B src/paired6.py after src/legacy6.py. The course engine is used
for exact initial observations. The deterministic compact simulator advances
both 16-episode batches, which must agree with the logged JAX order counts.
"""

import json
import sys
from pathlib import Path
from copy import deepcopy

import legacy6
from legacy6 import h, R, V, ev, read_json
from build_replay import scene

SOURCES = (V / "src", h.SRC)


def select_examples(data):
    """Use the first occurrence of each extremum, in the archived trial order."""
    assert data["hashes"] == h.fingerprint(h.SRC)
    for name, value in data["tests"].items():
        assert ev.sha(h.SRC / name) == value
    for name, value in data["sources"].items():
        assert ev.sha(V / "logs" / f"{name}.json") == value
    best = {}
    count = 0
    offsets = dict.fromkeys(legacy6.sets, 0)
    for name, _, spec, baseline in legacy6.original():
        for a in baseline:
            b = data["suites"][name][offsets[name]]
            offsets[name] += 1
            assert all(a[k] == b[k] for k in legacy6.fields)
            if a["partner"] != "neural":
                continue
            assert a["role"] in (0, 1) and a["map"] == spec["id"]
            assert len(a["orders"]) == len(b["orders"]) == ev.N
            for j, (old, new) in enumerate(zip(a["orders"], b["orders"], strict=True)):
                count += 1
                delta = new - old
                side = (delta > 0) - (delta < 0)
                if side not in best or abs(delta) > abs(best[side]["delta"]):
                    best[side] = dict(
                        suite=name, spec=spec, rows=[a, b], index=j, delta=delta
                    )
    assert count == 960 and all(
        offsets[n] == len(data["suites"][n]) for n in legacy6.sets
    )
    return [best[i] for i in (1, -1) if i in best] or [best[0]]


def bind_neural():
    """The imitation model uses V3 feature functions, independently of the tested policies."""
    sys.path.insert(0, str(h.V3))
    try:
        from neural_partner import Neural

        for name in ("core", "dynamics"):
            assert Path(sys.modules[name].__file__).resolve().parent == h.V3
            del sys.modules[name]
        return Neural
    finally:
        sys.path.pop(0)


def initial_observations(spec, row):
    from arena.engine import Engine

    return Engine(spec).reset(
        {k: row[k] for k in ("env_seeds", "random_spawn", "swap_starts")}
    )


def replay(root, jobs, starts, neural):
    """Keep each policy's module imports and caches isolated in a sequential run."""
    snapshot = h.fingerprint(root)
    modules = {p[:-3] for p in snapshot["agent"] if p.endswith(".py")}
    assert modules.isdisjoint(sys.modules)
    sys.path.insert(0, str(root))
    results = []
    seen = set()
    try:
        from submission import Agent
        from core import kitchen
        from dynamics import encode, decode, step

        for case, start in zip(jobs, starts, strict=True):
            row = case["rows"][SOURCES.index(root)]
            # The largest win and loss can share one 16-episode evaluation.
            if id(row) in seen:
                continue
            seen.add(id(row))
            targets = [
                job["index"] for job in jobs if job["rows"][SOURCES.index(root)] is row
            ]
            me = row["role"]
            obs = deepcopy(start)
            n = len(obs)
            assert n == ev.N
            actors = [None, None]
            actors[me] = Agent(str(root))
            actors[1 - me] = neural(R, h.TEMP, h.NOISE)
            for i, actor in enumerate(actors):
                actor.reset(row[f"seeds{i}"].copy(), i)
            k = kitchen(obs[0])
            states = [encode(k, o) for o in obs]
            totals = [0] * n
            frames = {j: [] for j in targets}
            for t in range(ev.HORIZON):
                actions = [actor.act_batch(obs) for actor in actors]
                assert all(len(a) == n for a in actions)
                for m, (a, b) in enumerate(zip(*actions, strict=True)):
                    assert type(a) is type(b) is int and 0 <= a < 6 and 0 <= b < 6
                    states[m], gain = step(k, states[m], a, b)
                    totals[m] += gain
                    if m in frames:
                        frames[m].append(dict(obs=obs[m], actions=[a, b], orders=gain))
                    obs[m] = decode(k, states[m], t + 1)
            assert totals == row["orders"], (
                root,
                row["map"],
                me,
                totals,
                row["orders"],
            )
            results.extend(
                scene(
                    dict(
                        row=row,
                        episode=j,
                        frames=frames[j],
                        terminal=obs[j],
                        spec=case["spec"],
                    )
                )
                for j in targets
            )
        assert h.fingerprint(root) == snapshot
        return results
    finally:
        sys.path.pop(0)
        for name in modules:
            if name in sys.modules:
                assert Path(sys.modules[name].__file__).resolve().parent == root
                del sys.modules[name]


def render(jobs, old, new):
    cases = []
    for job, a, b in zip(jobs, old, new, strict=True):
        assert all(
            a[k] == b[k] for k in ("seed", "grid", "pots", "roles", "episode", "name")
        )
        assert a["partner"] == b["partner"] == "neural"
        assert b["total"] - a["total"] == job["delta"]
        role = job["rows"][0]["role"]
        divergence = next(
            (
                t
                for t, (u, v) in enumerate(zip(a["frames"], b["frames"], strict=True))
                if u["p"][role]["a"] != v["p"][role]["a"]
            ),
            None,
        )
        assert divergence is not None or job["delta"] == 0
        for t, (u, v) in enumerate(zip(a["frames"], b["frames"], strict=True)):
            if t == divergence:
                # Before the first different move even the teammate's action agrees.
                assert all(u[k] == v[k] for k in ("loose", "pots", "orders"))
                assert u["p"][1 - role]["a"] == v["p"][1 - role]["a"]
                for left, right in zip(u["p"], v["p"], strict=True):
                    assert all(left[k] == right[k] for k in ("x", "y", "dir", "item"))
                break
            assert u == v
        cases.append(
            dict(
                suite=job["suite"],
                role=role,
                delta=job["delta"],
                divergence=divergence,
                scenes=[a, b],
            )
        )
        print(
            job["suite"],
            a["name"],
            "own role",
            role,
            "seed",
            a["seed"],
            "V5/V6",
            a["total"],
            b["total"],
            "first different action",
            divergence,
        )
    template = (h.SRC / "pairs6.template.html").read_text(encoding="utf-8-sig")
    assert template.count("/*CASES*/") == 1
    payload = json.dumps(cases, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return template.replace("/*CASES*/", payload)


def main():
    cases = select_examples(read_json(R / "logs/legacy6.json"))
    neural = bind_neural()
    batches = {}
    starts = []
    for c in cases:
        row = c["rows"][0]
        if id(row) not in batches:
            batches[id(row)] = initial_observations(c["spec"], row)
        starts.append(batches[id(row)])
    old, new = [replay(root, cases, starts, neural) for root in SOURCES]
    (R / "compare.html").write_text(render(cases, old, new), encoding="utf8")


if __name__ == "__main__":
    main()
