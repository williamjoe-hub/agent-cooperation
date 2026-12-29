"""Paired response-table intervention on both roles with the balanced partner.

python src/effect.py --workers 3
python src/effect.py --compare    # after benchmark.py --suite final

No checkpoint is edited. Only the in-memory copy of the response value table
is zeroed. The full learned returns come from the fingerprinted final run.
"""

import argparse
from importlib.metadata import version
import multiprocessing
import platform
from time import perf_counter

import benchmark as bench
from benchmark import ev, LOG, SRC, FULL_N, read_json, write_json
import numpy as np
from arena.maps import FAMILIES
from arena.common import digest


def zero_actor(row, side):
    if row["role"] != side:
        return bench.make_actor(row, side)
    from submission import Agent, Episode

    agent = Agent(str(SRC))
    agent.reset(row[f"seeds{side}"].copy(), side)

    def act(obs):
        if "learned_option" not in row:
            # The selected option depends on terrain and role only.
            row["learned_option"] = Episode(agent, obs[0]).response.option
            agent.response["value"].fill(0)
            row["zero_value_sha256"] = digest(agent.response["value"].tolist())
        actions = agent.act_batch(obs)
        if not all(s.response.option == 0 for s in agent.sessions):
            raise ValueError("Zeroed table must select option 0")
        return actions

    return act


def run_map(args):
    i, spec, hashes = args
    from arena.engine import Engine

    bench.check_snapshot(hashes)
    ev.N = FULL_N
    rows = [
        dict(
            map=spec["id"],
            family=spec["family"],
            split="public",
            partner="balanced",
            role=role,
            policy="zero_response",
            option=0,
            **ev.seed_config(i, spec),
        )
        for role in (0, 1)
    ]
    saved = ev.make_actor
    try:
        ev.make_actor = zero_actor
        ev.rollout(Engine(spec), rows)
    finally:
        ev.make_actor = saved
    bench.check_snapshot(hashes)
    print(spec["id"], [r["mean"] for r in rows], flush=True)
    return rows


def fingerprint():
    names = (
        "arena/engine.py",
        "arena/maps.py",
        "policy_lib.py",
        "evaluate.py",
        "benchmark.py",
    )
    runtime = {k: version(k) for k in ("numpy", "jax", "jaxlib", "jaxmarl", "flax")}
    return dict(
        sha256=bench.snapshot(),
        simulator=dict(runtime, python=platform.python_version()),
        benchmark_sha256={n: ev.sha(SRC / n) for n in names},
        effect_sha256=ev.sha(SRC / "effect.py"),
    )


def collect(workers):
    start = perf_counter()
    info = fingerprint()
    specs = bench.maps("final", "public")
    jobs = [(i, m, info["sha256"]) for i, m in specs]
    with multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        rows = [r for block in pool.map(run_map, jobs, chunksize=1) for r in block]
    if info != fingerprint():
        raise RuntimeError("Source or weights changed during evaluation")
    report = dict(
        **info,
        workers=workers,
        wall_seconds=perf_counter() - start,
        conditions=len(rows),
        episodes=len(rows) * FULL_N,
        horizon=ev.HORIZON,
        joint_steps=len(rows) * FULL_N * ev.HORIZON,
        maps=[m for i, m in specs],
        rows=rows,
    )
    write_json(LOG / "effect-zero.json", report)


def compare():
    from results import validate, key

    zero = read_json(LOG / "effect-zero.json")
    learned = read_json(LOG / "final.json")
    if learned["suite"] != "final" or learned["subset"] != "all":
        raise ValueError("Full final evaluation required")
    for k in ("sha256", "benchmark_sha256", "simulator", "horizon"):
        if learned[k] != zero[k]:
            raise ValueError(f"Unpaired source: {k}")
    cells = validate(learned)
    maps = [m for m in learned["maps"] if m["split"] == "public"]
    if maps != zero["maps"] or len(maps) != 10:
        raise ValueError("Wrong public map set")
    expected = [(m["id"], "balanced", role) for m in maps for role in (0, 1)]
    if list(map(key, zero["rows"])) != expected:
        raise ValueError("Missing, reordered or duplicate cells")
    rows = []
    deltas = {}
    rng = np.random.default_rng(2026)
    for z in zero["rows"]:
        frozen = cells[key(z)]
        for field in (
            "env_seeds",
            "seeds0",
            "seeds1",
            "family",
            "split",
            "random_spawn",
            "swap_starts",
        ):
            if z[field] != frozen[field]:
                raise ValueError(f"Unpaired {field}")
        if z["option"] != 0 or len(z["orders"]) != FULL_N:
            raise ValueError("Incorrect control")
        delta = np.subtract(frozen["orders"], z["orders"])
        if z["learned_option"] == 0 and delta.any():
            raise ValueError("Option 0 should reproduce identical returns")
        rows.append(
            dict(
                z,
                learned_orders=frozen["orders"],
                learned_mean=frozen["mean"],
                delta=delta.tolist(),
                delta_mean=float(delta.mean()),
            )
        )
        deltas.setdefault(z["map"], []).append(delta)

    # Within each map, resample episode indices jointly across roles and arms.
    samples = {}
    for m, ds in deltas.items():
        idx = rng.integers(0, FULL_N, size=(1000, FULL_N))
        samples[m] = np.mean(ds, axis=0)[idx].mean(axis=1)
    summary, by_family = {}, {}
    boot = []
    for family in FAMILIES:
        group = [r for r in rows if r["family"] == family]
        boot.append(np.mean([samples[r["map"]] for r in group], axis=0))
        by_family[family] = {
            k: float(np.mean([r[f] for r in group]))
            for k, f in (
                ("learned", "learned_mean"),
                ("zero", "mean"),
                ("delta", "delta_mean"),
            )
        }
    for k in ("zero", "learned", "delta"):
        summary[k] = float(np.mean([d[k] for d in by_family.values()]))
    summary["delta_ci95"] = np.percentile(np.mean(boot, axis=0), [2.5, 97.5]).tolist()
    summary["changed_options"] = sum(r["learned_option"] != 0 for r in rows)
    summary["better_same_worse"] = [
        sum(int(np.sign(r["delta_mean"])) == s for r in rows) for s in (1, 0, -1)
    ]
    report = dict(
        zero,
        rows=rows,
        summary=summary,
        by_family=by_family,
        partner="balanced",
        bootstrap_reps=1000,
        bootstrap_seed=2026,
        source_log_sha256={
            s: ev.sha(LOG / s) for s in ("effect-zero.json", "final.json")
        },
    )
    write_json(LOG / "effect.json", report)
    print(summary, by_family)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--compare", action="store_true")
    args = p.parse_args()
    if args.compare:
        compare()
    else:
        collect(args.workers)
