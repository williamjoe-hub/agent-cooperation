"""Online Monte Carlo control of the partner response, with role-specific contexts."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse, json, csv, hashlib
from time import perf_counter
import numpy as np
from core import kitchen
from cross import Cross, OPTIONS
from dynamics import initial, encode, decode, step
from policy_lib import greedy
from coord import load_library, connect

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
LOG = ROOT / "logs"
MAPS = json.loads((ROOT / "public-maps.json").read_bytes())
SEEDS = (17, 43, 89)
GAMES = 2
ROUNDS = 18
C = 1.45


def train_one(context):
    before = perf_counter()
    index, role = context
    spec = MAPS[index]
    bank = load_library(SRC / "skills.npz")
    records = []
    for train_seed in SEEDS:
        choose = np.random.default_rng([train_seed, index, role, 456])
        q = np.zeros(6)
        count = np.zeros(6)
        permutation = choose.permutation(6)
        for turn in range(ROUNDS):
            if turn < 6:
                a = int(permutation[turn])
            else:
                a = int(
                    np.argmax(
                        q
                        + C * np.sqrt(np.log(turn + 1) / count)
                        + choose.uniform(0, 1e-7, size=6)
                    )
                )
            returns = []
            for episode in range(GAMES):
                seed = int(choose.integers(0, 2**31))
                obs = initial(spec, seed)
                if episode % 2:
                    obs["players"].reverse()
                k = kitchen(obs)
                z = encode(k, obs)
                joint = connect(k, z, bank[tuple(map(tuple, obs["objects"]))])
                agent = Cross(a, role)
                agent.k = k
                rng = np.random.default_rng(seed)
                own = True
                orders = 0
                stop = 400
                for t in range(400):
                    if own and joint and t < len(joint):
                        our = joint[t][role]
                    else:
                        our = agent.policy(z, 400 - t)
                    their = greedy(decode(k, z, t), 1 - role, rng, "balanced")
                    nxt, r = (
                        step(k, z, our, their) if role == 0 else step(k, z, their, our)
                    )
                    if own and (
                        not joint
                        or t >= len(joint)
                        or (
                            their != joint[t][1 - role]
                            and nxt != step(k, z, *joint[t])[0]
                        )
                    ):
                        own = False
                        stop = t + 1
                    z = nxt
                    orders += r
                returns.append(orders)
                records.append(
                    dict(
                        map_id=spec["id"],
                        role=role,
                        seed=train_seed,
                        turn=turn + 1,
                        option=a,
                        episode=episode,
                        env_seed=seed,
                        swap=episode % 2,
                        orders=orders,
                        change_step=stop,
                        steps=400,
                    )
                )
            count[a] += 1
            q[a] += (np.mean(returns) - q[a]) / count[a]
    print(spec["id"], role, round(perf_counter() - before, 2), flush=True)
    return records


def export():
    rows = list(csv.DictReader((LOG / "response.csv").open()))
    q = np.zeros((3, len(MAPS), 2, 6))
    n = np.zeros_like(q)
    index = {m["id"]: i for i, m in enumerate(MAPS)}
    for r in rows:
        loc = (
            SEEDS.index(int(r["seed"])),
            index[r["map_id"]],
            int(r["role"]),
            int(r["option"]),
        )
        q[loc] += int(r["orders"])
        n[loc] += 1
    assert n.min() >= GAMES
    values = q / n
    np.savez(
        SRC / "response.npz",
        value=values.mean(0),
        features=np.array([kitchen(initial(m, 0)).vector for m in MAPS]),
    )
    print(values.mean(0).round(2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=9)
    p.add_argument("--export-only", action="store_true")
    args = p.parse_args()
    if not args.export_only:
        start = perf_counter()
        hashes = {
            f: hashlib.sha256((SRC / f).read_bytes()).hexdigest()
            for f in [
                "learn.py",
                "cross.py",
                "skills.npz",
                "coord.py",
                "dynamics.py",
                "core.py",
                "policy_lib.py",
            ]
        }
        jobs = [(i, role) for i in range(len(MAPS)) for role in (0, 1)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            recs = [r for block in pool.map(train_one, jobs) for r in block]
        assert all(
            hashlib.sha256((SRC / f).read_bytes()).hexdigest() == h
            for f, h in hashes.items()
        )
        with (LOG / "response.csv").open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(recs[0]))
            writer.writeheader()
            writer.writerows(recs)
        (LOG / "response.json").write_text(
            json.dumps(
                dict(
                    seconds=perf_counter() - start,
                    sha256=hashes,
                    workers=args.workers,
                    seeds=SEEDS,
                    rounds=ROUNDS,
                    games=GAMES,
                    options=OPTIONS,
                    episodes=len(recs),
                    joint_steps=400 * len(recs),
                    ucb=C,
                ),
                indent=2,
            )
        )
    export()
