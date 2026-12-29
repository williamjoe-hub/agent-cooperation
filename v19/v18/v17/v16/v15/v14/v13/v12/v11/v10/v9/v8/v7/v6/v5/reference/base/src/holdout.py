"""Out-of-sample stress test. No configuration is fitted to this set."""

from concurrent.futures import ProcessPoolExecutor
import argparse
from time import perf_counter
from evaluate import (
    LOG,
    SRC,
    ROOT,
    N,
    HORIZON,
    read_json,
    write_json,
    parameters,
    seed_config,
    sha,
    rollout,
    conditions,
)
from arena.maps import FAMILIES, generate
from submission import features


def run(pair):
    from arena.engine import Engine

    index, spec = pair
    cfg = seed_config(20 + index, spec)
    engine = Engine(spec)
    context = features(engine.reset(cfg)[0])
    rows = []
    for policy in ("final", "AB_1_fixed", "greedy"):
        option, flags = parameters(policy, context)
        for partner, role in conditions("ablation"):
            rows.append(
                dict(
                    map=spec["id"],
                    family=spec["family"],
                    split="extra",
                    policy=policy,
                    partner=partner,
                    role=role,
                    option=option,
                    flags=flags,
                    **cfg,
                )
            )
    rollout(engine, rows)
    print(spec["id"], [r["mean"] for r in rows], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    start = perf_counter()
    prior = read_json(LOG / "final.json")
    grids = {tuple(m["grid"]) for m in prior["maps"]}
    specs = []
    for f in FAMILIES:
        for seed in range(9201, 9207):
            m = dict(generate(f, seed), generator_seed=seed)
            assert tuple(m["grid"]) not in grids
            grids.add(tuple(m["grid"]))
            specs.append(m)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for chunk in pool.map(run, enumerate(specs)) for row in chunk]
    hashes = {
        f.relative_to(ROOT).as_posix(): sha(f) for f in (SRC / "submission.py", SRC / "model.npz")
    }
    assert hashes == prior["sha256"]
    write_json(
        LOG / "holdout.json",
        dict(
            maps=specs,
            rows=rows,
            episodes=N,
            horizon=HORIZON,
            sha256=hashes,
            workers=args.workers,
            wall_seconds=perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    main()
