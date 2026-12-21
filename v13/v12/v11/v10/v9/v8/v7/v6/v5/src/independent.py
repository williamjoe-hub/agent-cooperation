"""New generated layouts and spawn seeds; paired JAX test for V4 and V5."""

import time, argparse
from blind import run, scoring, h, FAMILIES, generate, ev, read_json, write_json
from pathlib import Path
from statistics import fmean
import numpy as np


def main(args):
    start = time.perf_counter()
    maps = [
        dict(generate(f, s), split="blind", generator_seed=s)
        for f in FAMILIES
        for s in args.seeds
    ]
    srcs = {"v4": h.ROOT / "v4" / "src", "v5": h.SRC}
    old = {
        tuple(m["grid"])
        for n in ("final", "extra", "fresh", "blind")
        for m in read_json(srcs["v4"].parent / "logs" / f"{n}.json")["maps"]
    }
    grids = {tuple(m["grid"]) for m in maps}
    assert len(grids) == 10 and not old.intersection(grids)
    hashes = {name: h.fingerprint(folder) for name, folder in srcs.items()}
    todo = [
        (20 + i, spec, v, folder, hashes[v])
        for i, spec in enumerate(maps)
        for v, folder in srcs.items()
    ]
    completed = {v: {} for v in srcs}
    with h.mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for v, j, rows in pool.imap_unordered(run, todo, chunksize=1):
            completed[v][j] = rows
            print(v, j, rows[0]["map"], [r["mean"] for r in rows], flush=True)
    scores = {}
    for v in srcs:
        rows = sum([completed[v][i] for i in range(20, 30)], [])
        scores[v] = dict(rows=rows, metrics=scoring(rows))
        print(v, scores[v]["metrics"])
    delta = []
    for a, b in zip(scores["v4"]["rows"], scores["v5"]["rows"], strict=True):
        for key in (
            "map",
            "role",
            "partner",
            "env_seeds",
            "seeds0",
            "seeds1",
            "swap_starts",
            "random_spawn",
        ):
            assert a[key] == b[key]
        delta.append([y - x for x, y in zip(a["orders"], b["orders"])])
    d = np.asarray(delta).reshape(10, 5, 16)
    w = np.array([0.5, 0.125, 0.125, 0.125, 0.125])
    per_map = (d * w[None, :, None]).sum(axis=1)
    rng = np.random.default_rng(2026)
    reps = np.stack(
        [rng.choice(row, size=(1000, len(row))).mean(axis=1) for row in per_map]
    ).mean(axis=0)
    result = dict(
        maps=maps,
        agents=hashes,
        script_sha256=ev.sha(Path(__file__)),
        seconds=time.perf_counter() - start,
        versions=scores,
        delta=dict(
            transfer=float(per_map.mean()),
            ci95=np.quantile(reps, [0.025, 0.975]).tolist(),
            wins=int((d > 0).sum()),
            losses=int((d < 0).sum()),
            ties=int((d == 0).sum()),
        ),
    )
    print(result["delta"])
    write_json(h.LOG / f"{args.name}.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--seeds", type=int, nargs=2, default=[44001, 44002])
    p.add_argument("--name", default="independent")
    main(p.parse_args())
