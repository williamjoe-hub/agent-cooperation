"""Run the submitted Agent via the fixed JAX Engine. One process per layout.

python src/benchmark.py --suite quick --subset public --workers 8
python src/benchmark.py --suite final --workers 10
python src/benchmark.py --suite fresh --workers 8
python src/benchmark.py --suite extra --workers 8
python src/benchmark.py --suite replay [--map NAME --partner balanced --role 1 --episode 3]

To resume, rerun an identical command. Cache shards include evaluator, runtime and
submission fingerprints. --no-cache forces all map workers to execute again.
"""

import argparse
from importlib.metadata import version
import multiprocessing
import os
import platform
from time import perf_counter

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np
import evaluate as ev
from arena.common import digest, read_json, write_json
from arena.maps import FAMILIES, generate
from freeze import manifest

LOG, ROOT, SRC = ev.LOG, ev.ROOT, ev.SRC
FRESH = (13511, 13512)
EXTRA = tuple(range(9201, 9207))
FULL_N = 16


def maps(suite, subset="all"):
    """Map indices are constant even when selecting a subset."""
    groups = list(enumerate(ev.maps_for("final")))
    if suite in ("extra", "fresh"):
        seeds, offset = (EXTRA, 20) if suite == "extra" else (FRESH, 50)
        groups = list(
            enumerate(
                [
                    dict(generate(f, s), split=suite, generator_seed=s)
                    for f in FAMILIES
                    for s in seeds
                ],
                offset,
            )
        )
    if subset != "all":
        groups = [(i, m) for i, m in groups if m["split"] == subset]
    if not groups or len(set(tuple(m["grid"]) for i, m in groups)) != len(groups):
        raise ValueError("Empty or duplicate evaluation layouts")
    return groups


def trials(suite):
    return list(ev.conditions("ablation" if suite == "extra" else "final"))


def make_actor(row, side):
    """Do not depend on v1-specific Controller internals or map predictions."""
    from submission import Agent

    seeds = row[f"seeds{side}"]
    if row["role"] in (-1, side):
        t = perf_counter()
        agent = Agent(str(SRC))
        agent.reset(seeds.copy(), side)
        row["init_seconds"] = max(row.get("init_seconds", 0.0), perf_counter() - t)

        def act(observations):
            batch = agent.act_batch(observations)
            if type(batch) is not list:
                raise TypeError("Agent.act_batch must return a list")
            return batch

        return act
    rngs = [np.random.default_rng(s) for s in seeds]
    return lambda obs: [
        ev.greedy(o, side, rng, row["partner"]) for o, rng in zip(obs, rngs)
    ]


def run_rows(spec, rows, trace=None):
    from arena.engine import Engine

    prev_n, prev_actor = ev.N, ev.make_actor
    ev.N, ev.make_actor = len(rows[0]["env_seeds"]), make_actor
    try:
        return ev.rollout(Engine(spec), rows, trace_index=trace)
    finally:
        ev.N, ev.make_actor = prev_n, prev_actor


def snapshot():
    return {f"src/{name}": ev.sha(SRC / name) for name in manifest()}


def run_one(job):
    idx, spec, suite, n, fingerprint = job
    if snapshot() != fingerprint:
        raise RuntimeError("Active policy differs from the frozen files")
    start = perf_counter()
    ev.N = n
    cfg = ev.seed_config(idx, spec)
    rows = [
        dict(
            map=spec["id"],
            family=spec["family"],
            split=spec["split"],
            policy="final",
            partner=partner,
            role=role,
            option=None,
            flags=None,
            reused_from=None,
            **cfg,
        )
        for partner, role in trials(suite)
    ]
    run_rows(spec, rows)
    if snapshot() != fingerprint:
        raise RuntimeError("Policy changed during evaluation")
    return idx, dict(rows=rows, worker_seconds=perf_counter() - start)


def check_snapshot(expected):
    if snapshot() != expected:
        raise RuntimeError(
            "Mismatching checksums. Freeze the same policy before replay."
        )


def replay(data, args):
    check_snapshot(data["sha256"])
    selected = [
        r
        for r in data["rows"]
        if all(
            getattr(args, f) is None or getattr(args, f) == r[f]
            for f in ("map", "partner", "role")
        )
    ]
    if not selected:
        raise ValueError("No matching evaluation condition")
    worst = min(selected, key=lambda r: r["mean"])
    episode = int(np.argmin(worst["orders"])) if args.episode is None else args.episode
    spec = next(m for m in data["maps"] if m["id"] == worst["map"])
    test = dict(worst)
    trace = run_rows(spec, [test], episode)
    if (
        test["orders"] != worst["orders"]
        or sum(f["orders"] for f in trace["frames"]) != worst["orders"][episode]
    ):
        raise ValueError("Frozen replay failed to reproduce orders")
    name = "replay" if args.suite == "replay" else "failure"
    write_json(
        LOG / f"{name}.json", dict(spec=spec, row=worst, episode=episode, **trace)
    )
    print(
        name,
        worst["map"],
        worst["partner"],
        worst["role"],
        episode,
        worst["orders"][episode],
        flush=True,
    )


def run_benchmark(args):
    suite, subset = args.suite, args.subset
    n = args.episodes if suite == "quick" else FULL_N
    specs = maps(suite, subset)
    hashes = snapshot()
    runtime = {k: version(k) for k in ("numpy", "jax", "jaxlib", "jaxmarl", "flax")}
    runtime["python"] = platform.python_version()
    scripts = {
        p: ev.sha(SRC / p)
        for p in (
            "arena/engine.py",
            "arena/maps.py",
            "policy_lib.py",
            "evaluate.py",
            "benchmark.py",
        )
    }
    signature = digest([hashes, scripts, runtime, n, trials(suite)])
    folder = ROOT / "build" / "bench" / signature[:24]
    caches = {i: folder / f"{i}-{digest(m)[:16]}.json" for i, m in specs}
    start = perf_counter()
    records, queue = {}, []

    def done(i, record, cached=False):
        if not cached:
            write_json(
                caches[i],
                dict(signature=signature, checksum=digest(record), record=record),
            )
        records[i] = record
        rows = record["rows"]
        print(
            f"{len(records):2}/{len(specs)} {rows[0]['map']:19s} "
            f"self {rows[0]['mean']:6.3f}  cross {np.mean([r['mean'] for r in rows[1:]]):6.3f}  "
            f"slowest batch {max(r['max_batch_seconds'] for r in rows):.3f}s  "
            f"{'cached' if cached else 'live'}  {perf_counter() - start:.1f}s",
            flush=True,
        )

    for i, spec in specs:
        if not args.no_cache and caches[i].is_file():
            chunk = read_json(caches[i])
            if (
                chunk["signature"] == signature
                and digest(chunk["record"]) == chunk["checksum"]
            ):
                done(i, chunk["record"], True)
                continue
        queue.append((i, spec, suite, n, hashes))
    cached = len(records)
    if queue:
        # Each worker owns one layout. No JIT cache or policy state is shared across layouts.
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(
            processes=min(len(queue), args.workers), maxtasksperchild=1
        ) as pool:
            for i, rec in pool.imap_unordered(run_one, queue, chunksize=1):
                done(i, rec)
    check_snapshot(hashes)
    if any(ev.sha(SRC / p) != h for p, h in scripts.items()):
        raise RuntimeError("Evaluation script changed during the run")
    result = dict(
        suite=suite,
        subset=subset,
        episodes=n,
        horizon=ev.HORIZON,
        workers=args.workers,
        wall_seconds=perf_counter() - start,
        cache_hits=cached,
        sha256=hashes,
        simulator=runtime,
        benchmark_sha256=scripts,
        maps=[m for _, m in specs],
        map_worker_seconds={m["id"]: records[i]["worker_seconds"] for i, m in specs},
        rows=[row for i, _ in specs for row in records[i]["rows"]],
    )
    name = suite + ("-" + subset if subset != "all" else "")
    write_json(LOG / f"{name}.json", result)
    if suite == "final" and subset == "all":
        replay(result, args)
    from results import summarize

    stat = summarize(result)
    print(name, stat["scores"], f"{result['wall_seconds']:.2f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--suite",
        choices=("quick", "final", "extra", "fresh", "replay"),
        default="final",
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--episodes", type=int, default=4, choices=range(2, 17, 2), help="quick only"
    )
    ap.add_argument("--subset", choices=("all", "public", "new"), default="all")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--map")
    ap.add_argument("--partner", choices=("self", "balanced", "delivery", "patient"))
    ap.add_argument("--role", type=int, choices=(-1, 0, 1))
    ap.add_argument("--episode", type=int, choices=range(FULL_N))
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("workers must be positive")
    if args.suite == "replay":
        replay(read_json(LOG / "final.json"), args)
        return
    if args.suite in ("extra", "fresh") and args.subset != "all":
        ap.error("subset requires quick/final")
    if any(getattr(args, k) is not None for k in ("map", "role", "partner", "episode")):
        ap.error("condition filters require --suite replay")
    run_benchmark(args)


if __name__ == "__main__":
    main()
