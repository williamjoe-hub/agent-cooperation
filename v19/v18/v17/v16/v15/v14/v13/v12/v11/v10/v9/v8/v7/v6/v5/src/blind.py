"""After freezing: ten further maps with one rule and one imitation teammate.
Combine with public self, balanced, delivery and the separately seeded neural
test on public maps to examine sensitivity to the composition of 120 cells.
This is a local stress test, not an estimator for a private leaderboard.
"""

import heldout as h
from arena.maps import FAMILIES, generate
from pathlib import Path
from statistics import fmean
import sys, time, argparse
import numpy as np
from arena.common import read_json, write_json
import evaluate as ev


def run(job):
    i, spec, name, folder, hashes = job
    if h.fingerprint(folder) != hashes:
        raise RuntimeError("Agent changed")
    from arena.engine import Engine

    sys.path.insert(0, str(h.V3))
    from neural_partner import Neural

    for mod in ("core", "dynamics"):
        assert Path(sys.modules[mod].__file__).resolve().parent == h.V3
        del sys.modules[mod]
    sys.path[0] = str(folder)
    from submission import Agent

    assert Path(sys.modules["submission"].__file__).resolve().parent == folder

    def build(row, side):
        seeds = row[f"seeds{side}"].copy()
        tic = time.perf_counter()
        if row["role"] in (-1, side):
            actor = Agent(str(folder))
            actor.reset(seeds, side)
            row["init_seconds"] = max(
                row.get("init_seconds", 0), time.perf_counter() - tic
            )
            return actor.act_batch
        if row["partner"] == "neural":
            actor = Neural(h.ROOT, h.TEMP, h.NOISE)
            actor.reset(seeds, side)
            return actor.act_batch
        rngs = [np.random.default_rng(v) for v in seeds]
        return lambda items: [
            ev.greedy(o, side, r, "balanced") for o, r in zip(items, rngs)
        ]

    ev.make_actor = build
    cfg = ev.seed_config(80 + i, spec)
    rows = [
        dict(
            map=spec["id"],
            policy="final",
            family=spec["family"],
            split="blind",
            partner=p,
            role=r,
            **cfg,
        )
        for p, r in (
            ("self", -1),
            ("balanced", 0),
            ("balanced", 1),
            ("neural", 0),
            ("neural", 1),
        )
    ]
    ev.rollout(Engine(spec), rows)
    if h.fingerprint(folder) != hashes:
        raise RuntimeError("Changed agent")
    return name, i, rows


def scoring(rows):
    avg = lambda p: fmean(x["mean"] for x in rows if x["partner"] == p)
    a, b, c = map(avg, ["self", "balanced", "neural"])
    cross = (b + c) / 2
    return dict(
        self=a,
        balanced=b,
        neural=c,
        cross=cross,
        transfer=(a + cross) / 2,
        zero=sum(r["orders"].count(0) for r in rows),
        max_batch=max(r["max_batch_seconds"] for r in rows),
        max_condition=max(r["act_seconds"] for r in rows),
    )


def main(workers):
    start = time.perf_counter()
    maps = [
        dict(generate(f, s), split="blind", generator_seed=s)
        for f in FAMILIES
        for s in (38201, 38202)
    ]
    prior = {
        tuple(x["grid"])
        for u in ["final", "fresh", "extra"]
        for x in read_json(h.V3.parent / "logs" / f"{u}.json")["maps"]
    }
    grids = {tuple(x["grid"]) for x in maps}
    assert len(grids) == 10 and not (grids & prior)
    versions = {"current": h.SRC}
    hashes = {k: h.fingerprint(folder) for k, folder in versions.items()}
    jobs = [
        (i, spec, version, folder, hashes[version])
        for i, spec in enumerate(maps)
        for version, folder in versions.items()
    ]
    out = {name: {} for name in versions}
    with h.mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for name, i, rows in pool.imap_unordered(run, jobs, chunksize=1):
            print(name, i, [x["mean"] for x in rows], flush=True)
            out[name][i] = rows
    baseline = read_json(h.ROOT / "v4" / "logs" / "blind.json")
    assert maps == baseline["maps"]
    data = {"v4": baseline["versions"]["current"]}
    hashes["v4"] = baseline["sha256"]["current"]
    for name, folder in versions.items():
        rows = sum((out[name][i] for i in range(10)), [])
        score = scoring(rows)
        public = read_json(folder.parent / "logs" / "results-final.json")["splits"][
            "public"
        ]
        neural = read_json(h.LOG / f"heldout-{name}.json")
        assert neural["sha256"]["agent"] == hashes[name]["agent"]
        public_cross = fmean(
            [
                fmean(public[p + "_" + str(r)] for r in (0, 1))
                for p in ("balanced", "delivery")
            ]
            + [neural["scores"]["aggregate"]]
        )
        mixed = (public["self"] * 2 + public_cross * 3 + score["transfer"] * 2) / 7
        data[name] = dict(
            rows=rows,
            score=score,
            public_self=public["self"],
            public_cross=public_cross,
            mixed=mixed,
        )
        print(name, score, "public cross", public_cross, "mixed", mixed)
    for old, new in zip(data["v4"]["rows"], data["current"]["rows"], strict=True):
        for key in (
            "map",
            "role",
            "partner",
            "seeds0",
            "seeds1",
            "env_seeds",
            "swap_starts",
            "random_spawn",
        ):
            assert old[key] == new[key]
    write_json(
        h.LOG / "blind.json",
        dict(
            maps=maps,
            workers=workers,
            versions=data,
            sha256=hashes,
            script=ev.sha(Path(__file__)),
            seconds=time.perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    main(ap.parse_args().workers)
