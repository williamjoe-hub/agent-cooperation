"""Simulator rollout helpers. Run benchmark.py for the full experiment."""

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
HOLDOUT_SEEDS = (7301, 7302)


def maps_for(suite):
    specs = [
        dict(m, split="public", generator_seed=None)
        for m in read_json(ROOT / "public-maps.json")
    ]
    if suite == "final":
        for family in FAMILIES:
            for seed in HOLDOUT_SEEDS:
                specs.append(
                    dict(generate(family, seed), split="new", generator_seed=seed)
                )
    assert len({tuple(m["grid"]) for m in specs}) == len(specs)
    return specs


def conditions(suite):
    yield "self", -1
    for partner in (
        ("balanced",) if suite == "ablation" else ("balanced", "delivery", "patient")
    ):
        for role in (0, 1):
            yield partner, role


def seed_config(index, spec):
    # Keep the same environment and stochastic policy draws across interventions.
    first = 80_000_000 + 1_000 * index
    return dict(
        env_seeds=list(range(first, first + N)),
        seeds0=list(range(first + 100, first + 100 + N)),
        seeds1=list(range(first + 200, first + 200 + N)),
        random_spawn=(spec["source"] == "generated"),
        swap_starts=True,
    )


def make_actor(row, side):
    from benchmark import make_actor as make

    return make(row, side)


def rollout(engine, rows, trace_index=None):
    """Batch whole conditions in JAX while keeping Agent calls at 16 episodes."""
    if trace_index is not None:
        assert len(rows) == 1
    seed = rows[0]
    obs = engine.reset(
        dict(
            env_seeds=seed["env_seeds"] * len(rows),
            random_spawn=seed["random_spawn"],
            swap_starts=seed["swap_starts"],
        )
    )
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
            chunk = obs[i * N : (i + 1) * N]
            for side, actor in enumerate(pair):
                if row["policy"] == "final" and row["role"] in (-1, side):
                    before = perf_counter()
                    batch = actor(chunk)
                    elapsed = perf_counter() - before
                    times[i] += elapsed
                    peaks[i] = max(peaks[i], elapsed)
                else:
                    batch = actor(chunk)
                if len(batch) != N or any(
                    type(a) is not int or not 0 <= a < 6 for a in batch
                ):
                    raise ValueError((row["map"], row["policy"], t, side, batch))
                actions[side].extend(batch)
        next_obs, reward, _ = engine.step(*actions)
        if trace_index is not None:
            k = trace_index
            frames.append(
                dict(
                    obs=obs[k],
                    actions=[actions[0][k], actions[1][k]],
                    orders=int(reward[k]),
                )
            )
        returns += reward  # Engine already checked and converted the shared reward.
        obs = next_obs
    assert np.all(returns == returns.astype(int))
    for i, (row, raw) in enumerate(zip(rows, returns.reshape(-1, N))):
        row.update(
            orders=raw.astype(int).tolist(),
            mean=float(raw.mean()),
            std=float(raw.std()),
            zero_rate=float(np.mean(raw == 0)),
        )
        if row["policy"] == "final":
            row.update(act_seconds=float(times[i]), max_batch_seconds=float(peaks[i]))
    if trace_index is not None:
        return dict(frames=frames, terminal=obs[trace_index])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
