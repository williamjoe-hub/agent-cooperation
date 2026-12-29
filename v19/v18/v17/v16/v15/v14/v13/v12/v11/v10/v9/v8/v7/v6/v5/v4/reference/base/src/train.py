"""Monte Carlo control of episode-long kitchen options on the ten public maps.

Run from the project root with python src/train.py --workers 5.
An export-only run reconstructs Q from recorded deliveries, without JAX.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
from importlib.metadata import version
from itertools import product
import json
import math
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("base", "A", "B", "AB")
SEEDS = (17, 43, 89)
MATCHES = (("self", -1), ("balanced", 0), ("balanced", 1))
ROUNDS, HORIZON, OPTIONS, BONUS = 12, 400, 6, 1.3
TRIALS = list(product(VARIANTS, SEEDS))


def objective(orders):
    """Orders are in match order. Both cross-play roles have equal weight."""
    a, b, c = orders
    return (2 * a + 1.5 * (b + c)) / 5


class Bandit:
    """One contextual Q-table row. No optimizer state is shared across rows."""

    def __init__(self, seed, map_index):
        self.rng = np.random.default_rng([seed, map_index, 0])
        self.warmup = self.rng.permutation(OPTIONS)
        self.q = np.zeros(OPTIONS)
        self.n = np.zeros(OPTIONS, dtype=int)

    def choose(self, t):
        if t <= OPTIONS:
            return int(self.warmup[t - 1])
        score = self.q + BONUS * np.sqrt(math.log(t) / self.n)
        return int(self.rng.choice(np.flatnonzero(score == score.max())))

    def update(self, action, reward):
        self.n[action] += 1
        self.q[action] += (reward - self.q[action]) / self.n[action]
        return float(self.q[action]), int(self.n[action])


def play_map(map_index, spec):
    # Lazy imports keep JAX out of the parent and of the export-only process.
    from arena.engine import Engine
    from policy_lib import greedy
    from submission import Controller, features

    started = perf_counter()
    engine = Engine(spec, horizon=HORIZON)
    policies = [Bandit(seed, map_index) for _, seed in TRIALS]
    random_spawn = spec["source"] == "generated"
    records, context = [], None
    for t in range(1, ROUNDS + 1):
        options = [p.choose(t) for p in policies]
        batch, agents, teammates = [], [], []
        for (variant, seed), option in zip(TRIALS, options):
            # Common random numbers pair the four ablations and the two roles.
            # These draws do not depend on option selection or prior rewards.
            rng = np.random.default_rng([seed, map_index, t])
            env, actor, partner = map(int, rng.integers(1, 2**31 - 1, size=3))
            for match, role in MATCHES:
                batch.append(dict(variant=variant, seed=seed, map_id=spec["id"],
                                  round=t, option=option, match=match, role=role,
                                  env_seed=env, agent_seed=actor,
                                  partner_seed=actor if role == -1 else partner,
                                  steps=HORIZON))
                agents.append(Controller(option, "A" in variant, "B" in variant, actor))
                teammates.append(np.random.default_rng(partner))
        obs = engine.reset(dict(env_seeds=[e["env_seed"] for e in batch],
                                random_spawn=random_spawn, swap_starts=False))
        if context is None:
            context = list(map(float, features(obs[0])))
        if any(list(features(o)) != context for o in obs):
            raise ValueError("Training contexts must be invariant to orientation and spawn")
        orders = np.zeros(len(batch))
        roles = [e["role"] for e in batch]
        for _ in range(HORIZON):
            actions = [[], []]
            for o, agent, rng, role in zip(obs, agents, teammates, roles):
                if role == -1:
                    left, right = agent.pair(o)
                    actions[0].append(left)
                    actions[1].append(right)
                else:
                    actions[role].append(agent.act(o, role))
                    actions[1 - role].append(greedy(o, 1 - role, rng, "balanced"))
            if any(type(a) is not int or not 0 <= a < 6 for row in actions for a in row):
                raise ValueError(f"Invalid actions {actions!r}")
            obs, team_orders, _ = engine.step(*actions)
            orders += team_orders  # Engine already returns one shared reward / 20.
        for i, (policy, action) in enumerate(zip(policies, options)):
            chunk = slice(3 * i, 3 * i + 3)
            reward = objective(orders[chunk])
            q, n = policy.update(action, reward)
            for episode, delivered in zip(batch[chunk], orders[chunk]):
                records.append(dict(**episode, orders=int(delivered),
                                    return_q=float(reward), q_after=q, visits=n))
    return map_index, context, records, perf_counter() - started


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(directory):
    """Replay the checked raw order log, then freeze individual and mean Q rows."""
    cfg = json.loads((directory / "train.json").read_text(encoding="utf-8"))
    names = cfg["maps"]
    features = np.asarray(cfg["features"], dtype=np.float64)
    if features.shape[0] != len(names) or not np.isfinite(features).all():
        raise ValueError("Bad feature matrix")
    with (directory / "train.csv").open(encoding="utf-8") as stream:
        table = {}
        for row in csv.DictReader(stream):
            key = (row["variant"], int(row["seed"]), row["map_id"],
                   int(row["round"]), row["match"], int(row["role"]))
            if key in table or int(row["steps"]) != HORIZON:
                raise ValueError(f"Duplicate or incomplete episode {key}")
            table[key] = row
    if len(table) * HORIZON != cfg["joint_steps"]:
        raise ValueError("Episode count mismatch")
    curves = []
    for variant in VARIANTS:
        flags = np.asarray(["A" in variant, "B" in variant])
        matrices = []
        for seed in SEEDS:
            rows = [Bandit(seed, i) for i in range(len(names))]
            for t in range(1, ROUNDS + 1):
                orders = []
                for name, bandit in zip(names, rows):
                    group = [table[variant, seed, name, t, m, r] for m, r in MATCHES]
                    delivered = [int(row["orders"]) for row in group]
                    orders.append(delivered)
                    option = bandit.choose(t)
                    reward = objective(delivered)
                    q, n = bandit.update(option, reward)
                    for row in group:
                        if (option != int(row["option"]) or n != int(row["visits"])
                                or reward != float(row["return_q"])
                                or not math.isclose(q, float(row["q_after"]), abs_tol=1e-12)):
                            raise ValueError(f"Q replay failed at {row}")
                raw = np.asarray(orders)
                curves.append(dict(variant=variant, seed=seed, round=t,
                                   steps=t * raw.size * HORIZON, mean_orders=raw.mean(),
                                   self_orders=raw[:, 0].mean(), cross_orders=raw[:, 1:].mean(),
                                   mean_return=np.mean([objective(o) for o in orders])))
            q = np.stack([row.q for row in rows])
            np.savez(directory / f"{variant}_{seed}.npz", features=features, q=q, flags=flags)
            matrices.append(q)
        np.savez(directory / f"{variant}.npz", features=features,
                 q=np.mean(matrices, axis=0), flags=flags)
    write_csv(directory / "curves.csv", curves)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "logs")
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    if args.export_only:
        export(args.output)
        return
    started = perf_counter()
    maps = json.loads((ROOT / "public-maps.json").read_text(encoding="utf-8"))
    names = [spec["id"] for spec in maps]
    matrices, batches, seconds = {}, {}, {}
    hashes = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
              for f in ("src/train.py", "src/submission.py", "src/policy_lib.py",
                        "src/arena/engine.py", "public-maps.json")}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(play_map, i, spec) for i, spec in enumerate(maps)]
        for job in as_completed(jobs):
            i, context, episodes, elapsed = job.result()
            matrices[i], batches[i], seconds[i] = context, episodes, elapsed
            print(f"{names[i]:20} {len(batches[i])} episodes in {seconds[i]:.1f}s",
                  flush=True)
    records = [episode for i in range(len(names)) for episode in batches[i]]
    cfg = dict(maps=names, features=[matrices[i] for i in range(len(names))],
               random_spawn=[m["source"] == "generated" for m in maps], swap_starts=False,
               variants=VARIANTS, seeds=SEEDS, horizon=HORIZON, options=OPTIONS,
               rounds=ROUNDS, ucb_coefficient=BONUS, matches=MATCHES,
               objective="0.4 * self + 0.3 * balanced_role0 + 0.3 * balanced_role1",
               joint_steps=len(records) * HORIZON, episodes=len(records),
               wall_seconds=perf_counter() - started, workers=args.workers,
               map_worker_seconds={name: seconds[i] for i, name in enumerate(names)},
               python=sys.version, platform=platform.platform(), numpy=np.__version__,
               simulator={p: version(p) for p in ("jax", "jaxlib", "flax", "jaxmarl")},
               sha256=hashes)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "train.csv", records)
    (args.output / "train.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    export(args.output)
    print(f"Verified {cfg['joint_steps']} joint steps, {cfg['wall_seconds']:.2f}s training")


if __name__ == "__main__":
    main()
