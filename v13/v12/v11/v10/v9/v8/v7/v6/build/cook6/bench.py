"""Evaluate paired cook-side policy variants on independently generated maps."""

from pathlib import Path
import os, sys, json, argparse, time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean

for n in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[n] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "v5" if (ROOT / "v5/src").exists() else ROOT
sys.path.insert(0, str(BASE / "src"))
sys.path.insert(1, str(ROOT / "build/zoo6"))
from dynamics import initial, encode, decode, step
from core import kitchen
from submission import Agent
from neural_partner import Neural
from arena.maps import generate
from policy_lib import greedy
import responder, hatch, numpy as np


@lru_cache(None)
def agents():
    return Agent(BASE / "src"), Neural(BASE)


def evaluate(task):
    seed, offset, n, modes, style = task
    policy, neural = agents()
    if style in ("rush", "team"):
        from partner6 import Partner

        neural = Partner(style)
    spec = (
        json.loads((ROOT / "public-maps.json").read_bytes())[seed]
        if seed in (2, 8)
        else generate("handoff", seed)
    )
    rows = []
    for name in modes:
        if name == "base":
            responder.provision = hatch.provision
        elif name == "selected":
            import cook6

            responder.provision = cook6.provision
        elif name in ("juggle", "clear", "keep", "late55"):
            import probe

            responder.provision = lambda actor, z: probe.pick(actor, z, name)
        else:
            import candidate

            responder.provision = candidate.set_mode(name)
        for j in range(n):
            x = offset + 64 * seed + j
            obs = initial(spec, x)
            k = kitchen(obs)
            if j % 2:
                obs["players"].reverse()
            z = encode(k, obs)
            role = int(z[0] in k.feed)
            assert z[role] not in k.feed
            policy.reset([x + 199], role)
            neural.reset([x + 800], 1 - role)
            rng = np.random.default_rng(x + 800)
            orders = idle = worst = spec_steps = high = 0
            deliveries = []
            changes = []
            idle_at = None
            for t in range(400):
                a = policy.act_batch([obs])[0]
                b = (
                    neural.act_batch([obs])[0]
                    if style in ("neural", "rush", "team")
                    else greedy(obs, 1 - role, rng, style)
                )
                z1, r = step(k, z, *((b, a) if role else (a, b)))
                idle = idle + 1 if z[4] == z1[4] else 0
                alt = policy.sessions[0].response
                spec_steps += int(alt.special)
                high += int(alt.special and alt.generic.error > 0.21)
                if idle > worst:
                    worst = idle
                    idle_at = [
                        t,
                        z,
                        a,
                        b,
                        alt.special,
                        round(alt.generic.error, 2),
                        alt.generic.mode,
                    ]
                if z[2:4] != z1[2:4] or z[5] != z1[5] or r:
                    changes.append(
                        [
                            t,
                            z[role + 2],
                            z[3 - role],
                            z1[role + 2],
                            z1[3 - role],
                            z1[4],
                            z1[5],
                        ]
                    )
                if r:
                    deliveries.append(t)
                orders += r
                z = z1
                obs = decode(k, z, t + 1)
            rows.append(
                dict(
                    id=spec["id"],
                    seed=seed,
                    style=style,
                    episode=j,
                    role=role,
                    tag=name,
                    orders=orders,
                    idle=worst,
                    at=idle_at,
                    deliveries=deliveries,
                    changes=changes if orders < 2 else [],
                    spec_steps=spec_steps,
                    high=high,
                    triggers=getattr(alt, "triggers", 0),
                )
            )
    print(
        style,
        spec["id"],
        [sum(r["orders"] for r in rows if r["tag"] == v) for v in modes],
        flush=True,
    )
    return rows


def summary(rows, modes):
    answer = {}
    for label, subset in [
        ("all", rows),
        ("generated", [r for r in rows if r["seed"] > 10]),
        ("public", [r for r in rows if r["seed"] < 10]),
    ]:
        if not subset:
            continue
        answer[label] = {}

        def select(v):
            return [r for r in subset if r["tag"] == v]

        base = select("base")
        for name in modes:
            records = select(name)
            assert [(r["seed"], r["episode"], r["role"]) for r in base] == [
                (r["seed"], r["episode"], r["role"]) for r in records
            ]
            totals = [r["orders"] for r in records]
            diff = [x - r["orders"] for x, r in zip(totals, base)]
            answer[label][name] = dict(
                n=len(totals),
                mean=round(mean(totals), 4),
                zero=totals.count(0),
                wins=sum(x > 0 for x in diff),
                losses=sum(x < 0 for x in diff),
                delta=round(mean(diff), 4),
                idle=round(mean(r["idle"] for r in records), 2),
                trigger=sum(r["triggers"] > 0 for r in records),
            )
            print(label, name, answer[label][name], flush=True)
    return answer


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offset", type=int, default=1982741)
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--modes", nargs="+", default=["base"])
    parser.add_argument("--styles", nargs="+", default=["neural"])
    parser.add_argument("--out", default="trial")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--maps", nargs=2, type=int, default=[61200, 61210])
    args = parser.parse_args()
    work = [
        (s, args.offset, args.n, args.modes, style)
        for s in (([2, 8] if args.public else []) + list(range(*args.maps)))
        for style in args.styles
    ]
    start = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = sum(pool.map(evaluate, work), [])
    data = dict(
        config=vars(args),
        rows=rows,
        summary=summary(rows, args.modes),
        seconds=time.perf_counter() - start,
    )
    (HERE / (args.out + ".json")).write_text(
        json.dumps(data, separators=(",", ":")), encoding="utf8"
    )
