"""Estimate per-layout returns for switching to additional partner-specific values."""

import os, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json, time, argparse, hashlib
import numpy as np
from statistics import mean
from functools import lru_cache

R = Path(__file__).resolve().parents[1]
B = R / "v5"
Z = R / "build" / "zoo6"
sys.path[:0] = [str(B / "src"), str(Z)]
from submission import Agent
from responder import load_values
from dynamics import step, encode, initial, decode
from core import kitchen
import responder, hatch
from context_policy import assign
from partner6 import Partner
from policy_lib import greedy
from arena.common import write_json

M = json.loads((R / "public-maps.json").read_bytes())


@lru_cache(None)
def init():
    return (
        Agent(B / "src"),
        load_values(R / "build/deliver6.npz"),
        load_values(R / "build/patient6.npz"),
    )


def run(job):
    number, style, n, offset = job
    agent, deliver, patient = init()
    spec = M[number]
    rows = []
    original = hatch.provision
    for trial in (0, 1):

        def activate(actor, z):
            if trial:
                assign(actor, z)
            if getattr(actor, "chosen", 0):
                actor.used[actor.chosen] += 1
            return original(actor, z)

        responder.provision = activate
        seeds = [offset + number * 1000 + i for i in range(n)]
        for i, seed in enumerate(seeds):
            role = i % 2
            ob = initial(spec, seed)
            if (i // 2) % 2:
                ob["players"].reverse()
            k = kitchen(ob)
            z = encode(k, ob)
            board = tuple(map(tuple, ob["objects"]))
            agent.reset([seed + 100], role)
            rng = np.random.default_rng(seed + 200)
            if style == "rush":
                mate = Partner("rush")
                mate.reset([seed + 200], 1 - role)
            score = 0
            for t in range(400):
                a = agent.act_batch([ob])[0]
                if not t:
                    actor = agent.sessions[0].response
                    actor.original = actor.table
                    actor.used = [0, 0, 0]
                    actor.variants = {1: deliver[board], 2: patient[board]}
                b = (
                    mate.act_batch([ob])[0]
                    if style == "rush"
                    else greedy(ob, 1 - role, rng, style)
                )
                z, d = step(k, z, *((b, a) if role else (a, b)))
                score += d
                ob = decode(k, z, t + 1)
            rows.append(
                dict(mode=trial, seed=seed, role=role, orders=score, uses=actor.used)
            )
    diff = [r["orders"] - q["orders"] for q, r in zip(rows[:n], rows[n:], strict=True)]
    print(number, style, round(mean(diff), 4), flush=True)
    return dict(index=number, style=style, n=n, delta=mean(diff), rows=rows)


def save(ordered):
    arrays = {}
    info = []
    for idx in range(10):
        cells = [t for t in ordered if t["index"] == idx]
        d = {t["style"]: t["delta"] for t in cells}
        assert set(d) == {"patient", "delivery", "balanced", "rush"}
        # Two independent sources of near-delivery behavior, one patient source.
        scores = {1: (d["delivery"] + d["rush"]) / 2, 2: d["patient"]}
        for m, label in [(1, "deliver6"), (2, "patient6")]:
            if scores[m] <= 0.125:
                continue
            # Do not enable a specialized policy on a large loss in the neutral control.
            if d["balanced"] < -0.25:
                continue
            if m == 1 and min(d["delivery"], d["rush"]) < -0.125:
                continue
            with np.load(R / "build" / (label + ".npz")) as a:
                for key in ("board", "key", "a", "q"):
                    arrays[key + str(m) + str(idx)] = a[key + str(idx)]
            info.append((idx, m, scores[m]))
    np.savez_compressed(R / "build/special6.npz", **arrays)
    print("chosen", info)
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--offset", type=int, default=729530)
    p.add_argument("--rebuild", action="store_true")
    a = p.parse_args()
    log = R / "logs" / "training-gate6.json"
    if a.rebuild:
        save(json.loads(log.read_bytes())["results"])
    else:
        jobs = [
            (i, s, a.n, a.offset)
            for i in (9, 7, 5, 4, 8, 3, 1, 0, 6, 2)
            for s in ("delivery", "patient", "rush", "balanced")
        ]
        start = time.perf_counter()
        with ProcessPoolExecutor(a.workers) as pool:
            ordered = list(pool.map(run, jobs))
        chosen = save(ordered)
        write_json(
            log,
            dict(
                config=vars(a),
                seconds=time.perf_counter() - start,
                selected=chosen,
                results=ordered,
            ),
        )
