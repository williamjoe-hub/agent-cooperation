"""Paired, full-horizon evaluations in the unmodified course simulator.

Run from the project root after training:
    python src/evaluate.py --suite ablation
    python src/evaluate.py --suite final
    python src/evaluate.py --suite replay --map forced_coord --partner patient --role 1 --episode 3

The final suite evaluates the actual frozen Agent. Replay checks all 16 returns
before writing one complete sequence of pre-action observations and rewards.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from arena.common import read_json, write_json
from arena.maps import FAMILIES, generate
from policy_lib import greedy

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
LOG = ROOT / "logs"
HORIZON, N = 400, 16
TRAIN_SEEDS = (17, 43, 89)
HOLDOUT_SEEDS = (7301, 7302)
CHECKPOINTS = [f"{v}_{s}" for v in ("base", "A", "B", "AB") for s in TRAIN_SEEDS]
FIXED = [f"AB_{a}_fixed" for a in range(6)]
ABLATION = ["random", "greedy", *FIXED, *CHECKPOINTS, "AB"]


def maps_for(suite):
    specs = [dict(m, split="public", generator_seed=None) for m in read_json(ROOT / "public-maps.json")]
    if suite == "final":
        for family in FAMILIES:
            for seed in HOLDOUT_SEEDS:
                specs.append(dict(generate(family, seed), split="new", generator_seed=seed))
    assert len({tuple(m["grid"]) for m in specs}) == len(specs)
    return specs


def conditions(suite):
    yield "self", -1
    for partner in (("balanced",) if suite == "ablation" else ("balanced", "delivery", "patient")):
        for role in (0, 1):
            yield partner, role


def seed_config(index, spec):
    # Keep the same environment and stochastic policy draws across interventions.
    first = 80_000_000 + 1_000 * index
    return dict(env_seeds=list(range(first, first + N)),
                seeds0=list(range(first + 100, first + 100 + N)),
                seeds1=list(range(first + 200, first + 200 + N)),
                random_spawn=(spec["source"] == "generated"), swap_starts=True)


def checkpoint(policy):
    return SRC / "model.npz" if policy == "final" else LOG / f"{policy}.npz"


def parameters(policy, feat):
    from submission import choose
    if policy in ("random", "greedy"):
        return None, None
    if policy in FIXED:
        return FIXED.index(policy), [True, True]
    with np.load(checkpoint(policy), allow_pickle=False) as archive:
        model = dict(archive)
    return int(choose(feat, model)), list(map(bool, model["flags"]))


def make_actor(row, side):
    """Allocate one actor for this condition and role, with independent RNGs."""
    from submission import Agent, Controller
    seeds = row[f"seeds{side}"]
    mode = row["policy"] if row["role"] in (-1, side) else row["partner"]
    if mode == "final":
        agent = Agent(str(SRC))
        agent.reset(seeds, side)
        return agent.act_batch
    if mode in ("greedy", "random", "balanced", "delivery", "patient"):
        rngs = [np.random.default_rng(s) for s in seeds]
        if mode == "random":
            return lambda obs: [int(rng.integers(6)) for rng in rngs]
        style = "balanced" if mode == "greedy" else mode
        return lambda obs: [greedy(o, side, rng, style) for o, rng in zip(obs, rngs)]
    controllers = [Controller(row["option"], *row["flags"], s) for s in seeds]
    return lambda obs: [c.act(o, side) for c, o in zip(controllers, obs)]


def rollout(engine, rows, trace_index=None):
    """Batch whole conditions in JAX while keeping Agent calls at 16 episodes."""
    if trace_index is not None:
        assert len(rows) == 1
    seed = rows[0]
    obs = engine.reset(dict(env_seeds=seed["env_seeds"] * len(rows),
                            random_spawn=seed["random_spawn"], swap_starts=seed["swap_starts"]))
    # N is even, so index parity for swapped starts is identical in every block.
    assert all(obs[i] == obs[i % N] for i in range(len(obs)))
    actors = [[make_actor(r, side) for side in (0, 1)] for r in rows]
    returns = np.zeros(len(obs))
    times = np.zeros(len(rows))
    peaks = np.zeros(len(rows))
    frames = []
    for t in range(HORIZON):
        actions = [[], []]
        for i, (row, pair) in enumerate(zip(rows, actors)):
            chunk = obs[i*N:(i+1)*N]
            for side, actor in enumerate(pair):
                if row["policy"] == "final" and row["role"] in (-1, side):
                    before = perf_counter()
                    batch = actor(chunk)
                    elapsed = perf_counter() - before
                    times[i] += elapsed
                    peaks[i] = max(peaks[i], elapsed)
                else:
                    batch = actor(chunk)
                if len(batch) != N or any(type(a) is not int or not 0 <= a < 6 for a in batch):
                    raise ValueError((row["map"], row["policy"], t, side, batch))
                actions[side].extend(batch)
        next_obs, reward, _ = engine.step(*actions)
        if trace_index is not None:
            k = trace_index
            frames.append(dict(obs=obs[k], actions=[actions[0][k], actions[1][k]],
                               orders=int(reward[k])))
        returns += reward  # Engine already checked and converted the shared reward.
        obs = next_obs
    assert np.all(returns == returns.astype(int))
    for i, (row, raw) in enumerate(zip(rows, returns.reshape(-1, N))):
        row.update(orders=raw.astype(int).tolist(), mean=float(raw.mean()),
                   std=float(raw.std()), zero_rate=float(np.mean(raw == 0)))
        if row["policy"] == "final":
            row.update(act_seconds=float(times[i]), max_batch_seconds=float(peaks[i]))
    if trace_index is not None:
        return dict(frames=frames, terminal=obs[trace_index])


def evaluate_map(index, spec, suite):
    from arena.engine import Engine
    from submission import features
    engine = Engine(spec)
    seed = seed_config(index, spec)
    first = engine.reset(seed)
    feat = features(first[0])
    assert all(np.array_equal(features(ob), feat) for ob in first)
    rows, unique = [], {}
    for policy in ABLATION if suite == "ablation" else ["final"]:
        option, flags = parameters(policy, feat)
        for partner, role in conditions(suite):
            row = dict(map=spec["id"], family=spec["family"], split=spec["split"],
                       policy=policy, partner=partner, role=role, option=option, flags=flags,
                       reused_from=None, **seed)
            # The model is used only once, to choose a map option. Identical
            # Controller arguments, partner and seeds imply identical trajectories.
            key = (policy if flags is None else (option, *flags), partner, role)
            if key in unique:
                row["reused_from"] = unique[key]["policy"]
            else:
                unique[key] = row
            rows.append((key, row))
    rollout(engine, list(unique.values()))
    for key, row in rows:
        if row["reused_from"] is not None:
            for field in ("orders", "mean", "std", "zero_rate"):
                row[field] = unique[key][field]
    return [row for _, row in rows]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_ablation(result):
    """Compare independent Agent instances to the Controller evaluation."""
    path = LOG / "ablation.json"
    if not path.exists():
        return None
    previous = read_json(path)
    hashes = previous["sha256"]
    if (hashes["src/submission.py"] != result["sha256"]["src/submission.py"] or
            hashes["logs/AB.npz"] != result["sha256"]["src/model.npz"]):
        return None
    def key(row):
        return row["map"], row["partner"], row["role"]
    final = {key(r): r for r in result["rows"]}
    fields = ("env_seeds", "seeds0", "seeds1", "random_spawn", "swap_starts",
              "option", "flags", "orders")
    matched = [r for r in previous["rows"] if r["policy"] == "AB"]
    assert len(matched) == 30
    for row in matched:
        for field in fields:
            if row[field] != final[key(row)][field]:
                raise AssertionError((key(row), field))
    return dict(conditions=len(matched), episodes=N*len(matched),
                orders_identical=True, ablation_sha256=sha(path))


def replay(data, args):
    from arena.engine import Engine
    for filename, digest in data["sha256"].items():
        if sha(ROOT / filename) != digest:
            raise RuntimeError(f"Changed since evaluation: {filename}")
    pool = [r for r in data["rows"] if (args.map is None or r["map"] == args.map)
            and (args.partner is None or r["partner"] == args.partner)
            and (args.role is None or r["role"] == args.role)]
    if not pool:
        raise ValueError("No matching condition in final.json")
    weakest = min(pool, key=lambda r: r["mean"])
    row = dict(weakest)
    spec = next(m for m in data["maps"] if m["id"] == row["map"])
    k = int(np.argmin(row["orders"])) if args.episode is None else args.episode
    trace = rollout(Engine(spec), [row], trace_index=k)
    if row["orders"] != weakest["orders"]:
        raise AssertionError((row["orders"], weakest["orders"]))
    assert sum(f["orders"] for f in trace["frames"]) == row["orders"][k]
    filename = "failure.json" if args.suite == "final" else "replay.json"
    write_json(LOG / filename, dict(spec=spec, row=weakest, episode=k, **trace))
    print(filename, row["map"], row["partner"], row["role"], k, row["orders"][k], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", required=True, choices=("ablation", "final", "replay"))
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--map")
    p.add_argument("--partner", choices=("self", "balanced", "delivery", "patient"))
    p.add_argument("--role", type=int, choices=(-1, 0, 1))
    p.add_argument("--episode", type=int, choices=range(N))
    args = p.parse_args()
    if args.suite == "replay":
        replay(read_json(LOG / "final.json"), args)
        return
    if any(v is not None for v in (args.map, args.partner, args.role, args.episode)):
        p.error("Condition filters require --suite replay")
    specs = maps_for(args.suite)
    models = [*CHECKPOINTS, "AB"] if args.suite == "ablation" else ["final"]
    files = [SRC / "submission.py", *(checkpoint(m) for m in models)]
    digests = {f.relative_to(ROOT).as_posix(): sha(f) for f in files}
    started = perf_counter()
    by_index = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(evaluate_map, i, m, args.suite): i for i, m in enumerate(specs)}
        for future in as_completed(pending):
            i = pending[future]
            by_index[i] = future.result()
            count = sum(r["reused_from"] is None for r in by_index[i])
            print(f"{len(by_index)}/{len(specs)} {specs[i]['id']} {count} runs "
                  f"{perf_counter()-started:.1f}s", flush=True)
    rows = [row for i in range(len(specs)) for row in by_index[i]]
    if any(sha(ROOT / f) != h for f, h in digests.items()):
        raise RuntimeError("A model or submission.py changed during evaluation")
    result = dict(suite=args.suite, episodes=N, horizon=HORIZON, workers=args.workers,
                  wall_seconds=perf_counter()-started, sha256=digests, maps=specs, rows=rows)
    if args.suite == "final":
        result["ablation_check"] = check_ablation(result)
    write_json(LOG / f"{args.suite}.json", result)
    if args.suite == "final":
        replay(result, args)


if __name__ == "__main__":
    main()
