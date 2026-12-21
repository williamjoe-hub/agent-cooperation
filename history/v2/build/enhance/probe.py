"""Development stress test of the online response. Uses local compact dynamics."""

import argparse
import json
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import core
import cross
import dynamics
from arena.maps import FAMILIES, generate


def run(task):
    spec, opt = task
    model = dict(np.load(Path(__file__).parents[2] / "src" / "model.npz"))
    table = {}
    for mode in opt.mode:
        cross.cached_search.cache_clear()
        cross.EXPERIMENT=1
        results = []
        latency = 0
        for role in [spec["mid"]]:
            for style, name in enumerate(["balanced", "delivery", "patient"][: opt.styles]):
                for n in range(opt.n):
                    seed = opt.seed + n + 100 * style
                    obs = dynamics.initial(spec, seed)
                    k = core.kitchen(obs)
                    state = dynamics.encode(k, obs)
                    option = core.choose(k.vector, model)
                    actor = cross.Cross(int(mode), role)
                    alt = core.Controller(option, True, True, seed)
                    if "," in mode:
                        actor.horizon, actor.beam = map(int, mode.split(","))
                    rng = np.random.default_rng(seed)
                    score = 0
                    for t in range(400):
                        obs = dynamics.decode(k, state, t)
                        a = time.perf_counter()
                        move = alt.act(obs, role) if mode == "base" else actor.act(obs)
                        latency += time.perf_counter() - a
                        if opt.exact:
                            from policy_lib import greedy

                            their = greedy(obs, 1 - role, rng, name)
                        elif rng.random() < [0.05, 0.035, 0.025][style]:
                            their = int(rng.integers(5))
                        else:
                            their = cross.intend(
                                k,
                                state[1 - role],
                                state[3 - role],
                                state[2 + role],
                                state[4],
                                state[5],
                                style,
                            )
                            if their < 0:
                                their = int(rng.integers(5)) if rng.random() < 0.15 else 4
                            elif (
                                their < 4
                                and k.moves[state[1 - role]][their] // 4 == state[role] // 4
                            ):
                                their = (
                                    int(rng.integers(5))
                                    if rng.random() < (0.1 if style == 2 else 0.25)
                                    else 4
                                )
                        state, r = dynamics.step(
                            k, state, *((their, move) if role else (move, their))
                        )
                        score += r
                    results.append(score)
        table[mode] = (
            statistics.mean(results),
            round(1e3 * latency / 400 / len(results), 3),
            results,
        )
    print(spec["id"], table, flush=True)
    return spec["family"], table


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--styles", type=int, default=1)
    p.add_argument("--seed", type=int, default=60017)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--mode", nargs="+", default=["base", "36,4"])
    p.add_argument("--exact", action="store_true")
    p.add_argument("--maps", nargs="+")
    p.add_argument("--gen", nargs="+", type=int)
    opt = p.parse_args()
    maps = json.load(open(Path(__file__).resolve().parents[2] / "public-maps.json"))
    if opt.gen:
        maps = [generate(f, s) for f in FAMILIES for s in opt.gen]
    if opt.maps:
        maps = [m for m in maps if m["id"] in opt.maps]
    maps = [dict(m, mid=n) for m in maps for n in range(2)]
    with ProcessPoolExecutor(opt.workers) as pool:
        data = list(pool.map(run, [(m, opt) for m in maps]))
    for mode in opt.mode:
        cross.cached_search.cache_clear()
        cross.EXPERIMENT=1
        means = {
            fam: statistics.mean(row[mode][0] for f, row in data if fam == f)
            for fam in {f for f, row in data}
        }
        print(
            mode,
            means,
            statistics.mean(means.values()),
            "latency ms",
            statistics.mean(row[mode][1] for f, row in data),
        )
