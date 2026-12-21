"""Paired public JAX test against a frozen behavioral clone (local use only).

python -B src/heldout.py --version v3 --workers 3
python -B src/heldout.py --version current --workers 3
The held-out variables are teammate policy and evaluation seeds, not layouts.
"""
import argparse
import ast
from importlib.metadata import version
import multiprocessing as mp
import os
from pathlib import Path
import platform
from statistics import fmean
import sys
from time import perf_counter

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["JAX_PLATFORMS"] = "cpu"
sys.dont_write_bytecode = True

import evaluate as ev
from arena.common import read_json, write_json

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
V3 = ROOT / "reference" / "src"
LOG = ROOT / "logs"
TEMP, NOISE = 0.90, 0.035


def fingerprint(folder):
    # Resolve the active dependencies independently of a possibly stale manifest.
    pending, files = [folder / "submission.py"], set(folder.glob("*.npz"))
    while pending:
        path = pending.pop()
        if path in files:
            continue
        files.add(path)
        for node in ast.walk(ast.parse(path.read_bytes())):
            names = []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            if isinstance(node, ast.Import):
                names = [n.name for n in node.names]
            for name in names:
                dep = folder / (name + ".py")
                if dep.is_file():
                    pending.append(dep)
    trained = read_json(LOG / "neural_training.json")["sha256"]
    for rel, sha in trained.items():
        path = V3 / Path(rel).name if rel in ("src/core.py", "src/dynamics.py") else ROOT / rel
        if ev.sha(path) != sha:
            raise RuntimeError(f"Neural partner dependency changed: {rel}")
    return dict(
        agent={p.name: ev.sha(p) for p in sorted(files)},
        neural=trained,
        evaluation={n: ev.sha(SRC / n) for n in (
            "heldout.py", "evaluate.py", "arena/engine.py", "arena/maps.py",
            "arena/common.py", "policy_lib.py",
        )},
    )


def trial(job):
    idx, spec, folder, hashes = job
    if fingerprint(folder) != hashes:
        raise RuntimeError("Evaluation inputs changed before initialization")
    from arena.engine import Engine

    # Each job has a fresh process. Bind Neural to the original teacher functions
    # first, then import the candidate into a clean module namespace.
    sys.path.insert(0, str(V3))
    from neural_partner import Neural
    for name in ("core", "dynamics"):
        if Path(sys.modules[name].__file__).resolve().parent != V3:
            raise RuntimeError(f"Unexpected neural dependency: {name}")
        del sys.modules[name]
    sys.path[0] = str(folder)
    from submission import Agent
    for name in hashes["agent"]:
        if name.endswith(".py") and name[:-3] in sys.modules:
            if Path(sys.modules[name[:-3]].__file__).resolve() != folder / name:
                raise RuntimeError(f"Wrong policy dependency: {name}")

    def make_actor(row, side):
        t0 = perf_counter()
        actor = Agent(str(folder)) if side == row["role"] else Neural(ROOT, TEMP, NOISE)
        actor.reset(row[f"seeds{side}"].copy(), side)
        if side == row["role"]:
            row["init_seconds"] = perf_counter() - t0
        return actor.act_batch

    # Same reset rules as benchmark.py, separate evaluation seed block.
    cfg = ev.seed_config(idx, spec)
    for key in ("env_seeds", "seeds0", "seeds1"):
        cfg[key] = [s + 17_000_000 for s in cfg[key]]
    rows = [
        dict(map=spec["id"], family=spec["family"], split="public", policy="final",
             role=r, partner="neural", partner_role=1-r, **cfg)
        for r in (0, 1)
    ]
    ev.make_actor = make_actor
    ev.rollout(Engine(spec), rows)
    if fingerprint(folder) != hashes:
        raise RuntimeError("Evaluation inputs changed during rollout")
    return idx, rows


def scores(rows):
    def by(key):
        return {k: fmean(r["mean"] for r in rows if r[key] == k)
                for k in sorted({r[key] for r in rows})}
    # Both roles have the same episode count on each map.
    families = by("family")
    return dict(aggregate=fmean(families.values()), by_family=families,
                by_map=by("map"), map_equal_mean=fmean(r["mean"] for r in rows),
                by_role={str(i): fmean(
                    fmean(r["mean"] for r in rows if r["family"] == f and r["role"] == i)
                    for f in families) for i in (0, 1)},
                zero_orders=sum(r["orders"].count(0) for r in rows))


def compare(data, base):
    for key in ("maps", "partner", "simulator", "horizon", "episodes_per_map_role"):
        if data[key] != base[key]:
            raise ValueError(f"Baseline mismatch: {key}")
    for key in ("neural", "evaluation"):
        if data["sha256"][key] != base["sha256"][key]:
            raise ValueError(f"Baseline mismatch: {key} hash")
    delta = []
    for new, old in zip(data["rows"], base["rows"], strict=True):
        for k in ("map", "role", "env_seeds", "seeds0", "seeds1", "random_spawn", "swap_starts"):
            if new[k] != old[k]:
                raise ValueError(f"Unpaired condition: {k}")
        diff = [a-b for a,b in zip(new["orders"], old["orders"], strict=True)]
        delta.append(dict(new, orders=diff, mean=fmean(diff)))
    result = scores(delta)
    result["ties"] = result.pop("zero_orders")
    result["wins"] = sum(o > 0 for r in delta for o in r["orders"])
    result["losses"] = sum(o < 0 for r in delta for o in r["orders"])
    result["baseline_agent_sha256"] = base["sha256"]["agent"]
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", choices=("v3", "current"), required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("workers must be positive")
    start = perf_counter()
    folder = V3 if args.version == "v3" else SRC
    hashes = fingerprint(folder)
    specs = ev.maps_for("public")
    assert len(specs) == 10 and ev.N == 16 and ev.HORIZON == 400
    jobs = [(i, m, folder, hashes) for i, m in enumerate(specs)]
    output = {}
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for i, pair in pool.imap_unordered(trial, jobs, chunksize=1):
            output[i] = pair
            print(f'{len(output):2}/10 {specs[i]["id"]:20} '
                  f'role0 {pair[0]["mean"]:.4f} role1 {pair[1]["mean"]:.4f} '
                  f'{perf_counter()-start:.1f}s', flush=True)
    if fingerprint(folder) != hashes:
        raise RuntimeError("Files changed between trials")
    rows = [row for i in range(len(specs)) for row in output[i]]
    runtime = {k: version(k) for k in ("jax", "jaxlib", "jaxmarl", "numpy", "flax")}
    runtime.update(python=platform.python_version(), platform="cpu", engine="arena.engine.Engine")
    data = dict(version=args.version, agent_folder=folder.parent.name + "/src",
                public_only=True, maps=specs, episodes_per_map_role=ev.N, horizon=ev.HORIZON,
                total_episodes=len(rows)*ev.N, workers=args.workers, simulator=runtime,
                partner=dict(name="Neural", temperature=TEMP, noise=NOISE, teacher="Controller"),
                role_definition="role is the candidate seat; seeds0 and seeds1 are indexed by seat",
                aggregation="equal weight per family, map within family, role within map and episode",
                sha256=hashes, scores=scores(rows), rows=rows, seconds=perf_counter()-start)
    base = LOG / "heldout-v3.json"
    if args.version == "current" and base.is_file():
        data["delta_vs_v3"] = compare(data, read_json(base))
        print("Paired deltas", data["delta_vs_v3"])
    path = LOG / f"heldout-{args.version}.json"
    write_json(path, data)
    summary = dict(data, rows=[
        {k: r[k] for k in ("map", "role", "partner_role", "env_seeds", "seeds0",
                            "seeds1", "random_spawn", "swap_starts", "mean", "zero_rate")}
        for r in rows
    ], raw_log_sha256=ev.sha(path))
    write_json(LOG / f"heldout-{args.version}-summary.json", summary)
    print(path, data["scores"], flush=True)


if __name__ == "__main__":
    main()
