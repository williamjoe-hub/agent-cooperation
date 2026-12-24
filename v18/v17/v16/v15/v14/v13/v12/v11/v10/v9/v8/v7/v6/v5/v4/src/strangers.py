"""Public-map stress test with two teammates outside the training pool.

python src/strangers.py --workers 6
python src/strangers.py --engine jax --workers 6

The compact simulator and the official engine have different reset RNGs.
The two tests are supplementary, outside the benchmark and model selection.
Runs with n < 16 are smoke checks and do not replace the full experiment.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

from arena.common import read_json, write_json
from arena.maps import FAMILIES
from core import kitchen
from dynamics import decode, encode, initial, step
from freeze import manifest
from submission import Agent


SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
BASE = ROOT / "base" / "src"
HORIZON = 400
NOISE = 0.08
PARTNERS = ("v1", "noisy_cook")


def snapshot():
    files = [SRC / name for name in manifest()]
    files += [BASE / "submission.py", BASE / "model.npz", ROOT / "public-maps.json"]
    files += [Path(__file__).resolve(), SRC / "arena/engine.py", SRC / "arena/maps.py"]
    return {
        p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
        for p in files
    }


def previous_agent():
    """Use a separate module namespace, controller instances, and frozen weights."""
    spec = spec_from_file_location("previous_submission", BASE / "submission.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Agent(BASE)


class NoisyCook:
    """Uses the same static route distances but a separate task assignment policy.

    Vary which workstation wins a tie per episode. Estimate plate travel time
    before committing to pickup; favor pots one onion away from cooking.
    """

    def reset(self, seeds, role):
        self.role = role
        self.rngs = [np.random.default_rng(seed) for seed in seeds]
        self.bias = [rng.choice([-1, 1]) for rng in self.rngs]

    def act_batch(self, observations):
        return [
            self.choose(ob, rng, sign)
            for ob, rng, sign in zip(observations, self.rngs, self.bias)
        ]

    def choose(self, ob, rng, sign):
        if rng.random() < NOISE:
            return int(rng.integers(5))
        k = kitchen(ob)
        z = encode(k, ob)
        pose, hand = z[self.role], z[self.role + 2]
        peer, held = z[1 - self.role], z[3 - self.role]
        items = dict(z[5])
        filling = [(p, t) for p, t in zip(k.pots, z[4]) if t > 20]
        cooking = [(p, t) for p, t in zip(k.pots, z[4]) if t <= 20]
        options = []

        def offer(targets, penalty=0):
            for c in targets:
                if pose in k.dist[c]:
                    options.append((k.dist[c][pose] + penalty, sign * c, c))

        if hand == 9:
            offer(k.goals)
        elif pose in k.feed:
            if hand == 1:
                if cooking and held != 5 and 5 not in items.values():
                    offer(k.plates, -16)
                if filling and sum(h == 3 for h in items.values()) < 2:
                    offer(k.onions)
            else:
                for b in k.bridge:
                    if b not in items:
                        offer([b], 0.65 * k.relay[b])
        elif hand == 3:
            for p, timer in filling:
                offer([p], 3 * (timer - 21))
            if not filling:
                offer([c for c in k.counters if c not in items])
        elif hand == 5:
            for p, timer in cooking:
                offer([p], 0.4 * timer)
            if not cooking:
                offer([c for c in k.counters if c not in items])
        else:
            offer([c for c, h in items.items() if h == 9], -32)
            if filling:
                offer(k.onions, 2)
                offer([c for c, h in items.items() if h == 3])
            if cooking and held != 5:
                for b in k.plates + tuple(c for c, h in items.items() if h == 5):
                    if pose in k.dist[b]:
                        slack = min(
                            t - k.dist[b][pose] - k.link[b, p] for p, t in cooking
                        )
                        if slack <= 4 or not filling:
                            offer([b], -16)
        if not options:
            return 4
        goal = min(options)[2]
        a = k.first[goal][pose]
        if a < 4 and k.moves[pose][a] // 4 == peer // 4:
            alt = k.detour(pose, peer // 4, goal)
            return alt if alt >= 0 else 4
        return a


def start_compact(spec, seeds):
    batch = []
    for i, seed in enumerate(seeds):
        ob = initial(spec, seed)
        if i % 2:
            p, q = ob["players"]
            p["position"], q["position"] = q["position"], p["position"]
        batch.append(ob)
    return batch


def run_layout(job):
    index, spec, n, backend, expected = job
    if snapshot() != expected:
        raise RuntimeError("Experiment inputs changed")
    engine = None
    if backend == "jax":
        from arena.engine import Engine

        engine = Engine(spec)
    start = 310000 + index * 1000
    env, ours, theirs = [
        [start + offset + i for i in range(n)] for offset in (0, 100, 200)
    ]
    case = dict(
        env_seeds=env, random_spawn=spec["source"] == "generated", swap_starts=True
    )
    rows = []
    for partner in PARTNERS:
        for role in (0, 1):
            begin = perf_counter()
            actor = Agent(SRC)
            other = previous_agent() if partner == "v1" else NoisyCook()
            actor.reset(ours.copy(), role)
            other.reset(theirs.copy(), 1 - role)
            obs = engine.reset(case) if engine else start_compact(spec, env)
            k = kitchen(obs[0])
            states = [encode(k, ob) for ob in obs]
            spawn = [s[:2] for s in states]
            scores = np.zeros(n, dtype=np.int64)
            batch_seconds = []
            trace = sha256()
            for t in range(HORIZON):
                before = perf_counter()
                a = actor.act_batch(obs)
                batch_seconds.append(perf_counter() - before)
                b = other.act_batch(obs)
                left, right = (b, a) if role else (a, b)
                if (
                    len(a) != n
                    or len(b) != n
                    or not all(type(v) is int and 0 <= v < 6 for v in a + b)
                ):
                    raise ValueError("Invalid action batch")
                trace.update(bytes(left + right))
                if engine:
                    obs, orders, _ = engine.step(left, right)
                    if not np.array_equal(orders, orders.astype(int)):
                        raise ValueError("Non-integral reward")
                    scores += orders.astype(int)
                else:
                    for j in range(n):
                        states[j], orders = step(k, states[j], left[j], right[j])
                        scores[j] += orders
                    obs = [decode(k, s, t + 1) for s in states]
            rows.append(
                dict(
                    map=spec["id"],
                    family=spec["family"],
                    partner=partner,
                    role=role,
                    **case,
                    actor_seeds=ours,
                    partner_seeds=theirs,
                    initial_poses=spawn,
                    orders=scores.tolist(),
                    mean=float(scores.mean()),
                    std=float(scores.std()),
                    normal=float(scores[::2].mean()),
                    swapped=float(scores[1::2].mean()),
                    zero_rate=float(np.mean(scores == 0)),
                    zero_count=int(np.sum(scores == 0)),
                    joint_actions_sha256=trace.hexdigest(),
                    seconds=perf_counter() - begin,
                    actor_seconds=sum(batch_seconds),
                    max_batch_seconds=max(batch_seconds),
                )
            )
    print(
        spec["id"],
        " ".join(f"{r['partner']}/{r['role']}={r['mean']:.3f}" for r in rows),
        flush=True,
    )
    return rows


def summary(rows):
    """Equal family weights. Each public map has the same number of roles and games."""

    def by_family(field):
        return {
            f: float(np.mean([r[field] for r in rows if r["family"] == f]))
            for f in FAMILIES
        }

    def average(field):
        return float(np.mean(list(by_family(field).values())))

    return dict(
        mean=average("mean"),
        family_means=by_family("mean"),
        normal=average("normal"),
        swapped=average("swapped"),
        mean_within_condition_std=average("std"),
        zero_rate=average("zero_rate"),
        zero_count=sum(r["orders"].count(0) for r in rows),
        episodes=sum(len(r["orders"]) for r in rows),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=16, choices=range(2, 17, 2))
    p.add_argument("--engine", choices=("compact", "jax"), default="compact")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    start = perf_counter()
    maps = read_json(ROOT / "public-maps.json")
    hashes = snapshot()
    jobs = [(i, spec, args.n, args.engine, hashes) for i, spec in enumerate(maps)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for batch in pool.map(run_layout, jobs) for row in batch]
    if snapshot() != hashes:
        raise RuntimeError("Experiment inputs changed during evaluation")
    if len(rows) != 40:
        raise ValueError("Expected ten maps, two partners and both roles")
    groups = {}
    for name in PARTNERS:
        group = [r for r in rows if r["partner"] == name]
        groups[name] = dict(
            **summary(group),
            roles=[summary([r for r in group if r["role"] == role]) for role in (0, 1)],
        )
    report = dict(
        engine=args.engine,
        horizon=HORIZON,
        episodes_per_condition=args.n,
        workers=args.workers,
        wall_seconds=perf_counter() - start,
        joint_steps=HORIZON * args.n * len(rows),
        noise_probability=NOISE,
        swapped_indices=list(range(1, args.n, 2)),
        sha256=hashes,
        summary=summary(rows),
        partners=groups,
        rows=rows,
    )
    print(report["summary"], f"{report['wall_seconds']:.1f}s")
    for name, g in groups.items():
        print(name, "mean", g["mean"], "roles", [r["mean"] for r in g["roles"]])
    if args.n == 16:
        name = "strangers" if args.engine == "compact" else "strangers-jax"
        write_json(ROOT / "logs" / f"{name}.json", report)


if __name__ == "__main__":
    main()
