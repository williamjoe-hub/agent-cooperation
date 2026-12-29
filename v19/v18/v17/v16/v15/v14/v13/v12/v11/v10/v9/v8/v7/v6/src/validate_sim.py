"""Lockstep differential test against the fixed course Engine.

The first state of each trajectory comes from Engine.reset(). The fast state
is then advanced autonomously for 400 steps, never resynced from observations.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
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
from core import Controller, kitchen
from dynamics import encode, step, decode
from policy_lib import DIRS, greedy


ROOT = Path(__file__).resolve().parents[1]
GENERATED = (41171, 41172)
MODES = ["random"] * 4 + [f"pair_{i}" for i in range(6)] + [
    "balanced", "delivery", "patient", "cross_0", "cross_1", "noisy_pair"
]
FIELDS = ("width", "height", "walls", "objects", "players", "step", "remaining")
HORIZON = 400


def match(ob, state, k, t, where):
    if encode(k, ob) != state:
        raise AssertionError((where, "state", encode(k, ob), state))
    out = decode(k, state, t)
    for field in FIELDS:
        if out[field] != ob[field]:
            raise AssertionError((where, field, ob[field], out[field]))
    # Only pots have defined timer semantics. The engine also writes cosmetic
    # direction codes at player positions, reproduced in 'players' above.
    for cell in k.pots:
        y, x = divmod(cell, k.w)
        if out["pot_timers"][y][x] != ob["pot_timers"][y][x]:
            raise AssertionError((where, "pot", x, y))


def actor(mode, seed):
    rng = np.random.default_rng(seed)
    if mode == "random":
        return lambda ob: rng.integers(6, size=2).tolist()
    if mode.startswith("pair_"):
        return Controller(int(mode[-1]), True, True, seed).pair
    if mode == "noisy_pair":
        ctrl = Controller(2, True, True, seed)
        def noisy(ob):
            a = list(ctrl.pair(ob))
            if rng.random() < 0.2:
                a[int(rng.integers(2))] = int(rng.integers(6))
            return a
        return noisy
    if mode.startswith("cross_"):
        role = int(mode[-1])
        ctrl = Controller(3, True, True, seed)
        def mixed(ob):
            a = list(ctrl.pair(ob))
            a[1-role] = greedy(ob, 1-role, rng, "balanced")
            return a
        return mixed
    return lambda ob: [greedy(ob, i, rng, mode) for i in (0, 1)]


def check_motion(ob, acts, state, blocked, stats, where):
    """Check swap, common destination and wall bounces independently."""
    pos, intended, faces = [], [], []
    for p, a in zip(ob["players"], acts):
        x, y = p["position"]
        pos.append((x, y))
        dx, dy = DIRS[p["direction"]]
        faces.append((x + dx, y + dy))
        if a < 4:
            dx, dy = DIRS[a]
            if not ob["walls"][y+dy][x+dx]:
                x += dx
                y += dy
            else:
                stats["wall_moves"] += 1
        intended.append((x, y))
    if intended == pos[::-1]:
        stats["swaps_prevented"] += 1
        intended = pos
    elif intended[0] == intended[1]:
        stats["same_destination"] += 1
        intended = pos
    if acts[0] == acts[1] == 5 and faces[0] == faces[1]:
        stats["same_tile_interactions"] += 1
    post = [(s // 4 % ob["width"], s // 4 // ob["width"]) for s in state[:2]]
    if post != intended:
        raise AssertionError((where, "motion", intended, post))
    n = sum(a < 4 and v == w for a, v, w in zip(acts, pos, post))
    if n != blocked:
        raise AssertionError((where, "blocked", int(blocked), n))
    stats["blocked_moves_including_walls"] += n


def validate(pair):
    from arena.engine import Engine
    index, spec = pair
    seeds = [932000 + 100 * index + i for i in range(len(MODES))]
    policy_seeds = [s + 10000 for s in seeds]
    engine = Engine(spec)
    case = dict(env_seeds=seeds, random_spawn=spec["source"]=="generated", swap_starts=True)
    obs = engine.reset(case)
    k = kitchen(obs[0])
    states = [encode(k, ob) for ob in obs]
    actors = [actor(m, s) for m, s in zip(MODES, policy_seeds)]
    counts = Counter()
    totals = [0] * len(obs)
    trace = hashlib.sha256()
    for i, ob in enumerate(obs):
        match(ob, states[i], k, 0, (spec["id"], i, 0))
    for t in range(HORIZON):
        acts = [choose(ob) for choose, ob in zip(actors, obs)]
        left, right = zip(*acts)
        trace.update(bytes(left + right))
        nxt, rewards, blocked = engine.step(list(left), list(right))
        for i, ab in enumerate(acts):
            where = spec["id"], i, MODES[i], t, ab
            old = states[i]
            states[i], orders = step(k, old, *ab)
            match(nxt[i], states[i], k, t+1, where)
            check_motion(obs[i], ab, states[i], blocked[i], counts, where)
            if rewards[i] != orders:
                raise AssertionError((where, "orders", float(rewards[i]), orders))
            counts["inventory_changes"] += sum(x != y for x, y in zip(old[2:4], states[i][2:4]))
            counts["counter_changes"] += old[5] != states[i][5]
            counts["pot_changes"] += old[4] != states[i][4]
            totals[i] += orders
        obs = nxt
    print(spec["id"], sum(totals), "orders, OK", flush=True)
    return dict(map=spec["id"], map_hash=spec["map_hash"], generator_seed=spec.get("generator_seed"),
                **case, policy_seeds=policy_seeds, orders=totals, coverage=dict(counts),
                joint_actions_sha256=trace.hexdigest())


def hashes():
    names = ["dynamics.py", "core.py", "validate_sim.py", "arena/engine.py", "policy_lib.py"]
    return {name: hashlib.sha256((ROOT/"src"/name).read_bytes()).hexdigest() for name in names}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    specs = read_json(ROOT / "public-maps.json")
    specs += [dict(generate(f, seed), generator_seed=seed) for f in FAMILIES for seed in GENERATED]
    assert len({tuple(s["grid"]) for s in specs}) == len(specs)
    snapshot = hashes()
    tic = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(validate, enumerate(specs)))
    if hashes() != snapshot:
        raise RuntimeError("Simulator or controller changed during validation")
    episodes = len(rows) * len(MODES)
    counts = sum((Counter(r["coverage"]) for r in rows), Counter())
    result = dict(maps=len(specs), episodes=episodes, horizon=HORIZON, joint_steps=episodes*HORIZON,
                  states_checked=episodes*(HORIZON+1), mismatches=0,
                  orders=sum(sum(r["orders"]) for r in rows), coverage=dict(counts),
                  checked=list(FIELDS)+["pot_timers at pots", "orders", "blocked", "collision motion"],
                  initialization="Engine.reset, no resynchronization; dynamics.initial not tested",
                  modes=MODES, sha256=snapshot, rows=rows, workers=args.workers,
                  wall_seconds=perf_counter()-tic)
    write_json(ROOT / "logs" / "dynamics_check.json", result)
    print(result["joint_steps"], "joint steps passed", counts)


if __name__ == "__main__":
    main()
