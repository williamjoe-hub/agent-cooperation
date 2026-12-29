"""Offline preimage expansion at a trained skill's first interaction.

Use the independent motion of the second cook to admit more legal starts,
without changing the skill after the second cook's first interaction.
"""

from pathlib import Path

from offline import ROOT, MAPS, SRC, kitchen, initial, step
import numpy as np
import json
import os
import subprocess
import argparse
import graph
from concurrent.futures import ThreadPoolExecutor
from coord import load_library, distance

OUT = ROOT / "build" / "retime"
OUT.mkdir(parents=True, exist_ok=True)


def recheck(k, poses, actions):
    z = (*poses, 1, 1, (23, 23), ())
    deliveries = []
    for t, ab in enumerate(actions):
        z, r = step(k, z, *divmod(ab, 6))
        deliveries.extend([t + 1] * r)
    return deliveries


def backward(k, poses, actions, idx):
    # Before its first interaction, cook idx only needs to avoid the other cook.
    n = next((t for t, a in enumerate(actions) if divmod(a, 6)[idx] == 5), 0)
    if not n:
        return
    z = (*poses, 1, 1, (23, 23), ())
    other = [z[1 - idx] // 4]
    for a in actions[:n]:
        z, r = step(k, z, *divmod(a, 6))
        other.append(z[1 - idx] // 4)
    goal = z[idx]
    frontier = {goal: []}
    for t in reversed(range(n)):
        new = {}
        partner = divmod(actions[t], 6)[1 - idx]
        for s, moves in k.moves.items():
            if s // 4 == other[t]:
                continue
            for a, nxt in enumerate(moves[:5]):
                if nxt not in frontier:
                    continue
                if s // 4 == other[t + 1] and nxt // 4 == other[t]:
                    continue
                new[s] = [6 * partner + a if idx else 6 * a + partner] + frontier[nxt]
                break
        frontier = new
    for s, commands in frontier.items():
        start = list(poses)
        start[idx] = s
        yield tuple(start), commands + actions[n:]


def coverage(k, entries, quota):
    # Exact fraction of uniform ordered starts reaching quota, with both headings.
    poses = np.array(sorted(k.moves))
    mask = poses[:, None] // 4 != poses[None, :] // 4
    ok = np.zeros_like(mask)
    for (a, b), ticks, path in entries:
        if len(ticks) < quota:
            continue
        left, right = distance(k, a), distance(k, b)
        limit = 400 - ticks[quota - 1]
        i = np.array([left.get(s, 999) <= limit for s in poses])
        j = np.array([right.get(s, 999) <= limit for s in poses])
        ok |= i[:, None] & j[None, :]
    # Resolve the upper bound only on starts where collision matters.
    from coord import route

    exact = 0
    for i, j in zip(*np.nonzero(mask & ok)):
        s, t = int(poses[i]), int(poses[j])
        for (a, b), ticks, path in entries:
            if len(ticks) < quota:
                continue
            limit = 400 - ticks[quota - 1]
            if distance(k, a).get(s, 999) > limit or distance(k, b).get(t, 999) > limit:
                continue
            if route(k, (s, t), (a, b), limit) is not None:
                exact += 1
                break
    return [int(exact), int(mask.sum())]


def build(i, arr, extra=()):
    k = kitchen(initial(MAPS[i], 0))
    tag = str(i)
    rows = [
        (tuple(s), [a for a in ticks if a < 999], actions)
        for s, ticks, actions in zip(
            arr["poses" + tag].tolist(),
            arr["orders" + tag].tolist(),
            arr["move" + tag].tolist(),
        )
    ]
    best = max(len(t) for s, t, a in rows)
    cache = {}

    def add(s, t, a):
        key = tuple(
            s[j]
            if next((divmod(u, 6)[j] for u in a if divmod(u, 6)[j] != 4), 4) == 5
            else -(s[j] // 4)
            for j in range(2)
        )
        if key in cache and cache[key][1][-1] <= t[-1]:
            return
        if recheck(k, s, a[: t[-1]]) != t:
            return
        cache[key] = (s, t, a[: t[-1]])

    for s, t, a in rows:
        if len(t) == best:
            add(s, t, a)
    old = {key: t[-1] for key, (_, t, _) in cache.items()}
    for s, t, a in list(extra) + list(cache.values()):
        if len(t) != best:
            continue
        for j in (0, 1):
            add(s, t, a)
            for ss, aa in backward(k, s, a, j):
                add(ss, t, aa)
    new = [x for key, x in cache.items() if x[1][-1] < old.get(key, 999)]
    for s, t, a in new:
        rows.append((s, t, a))
    arr["poses" + tag] = np.asarray([s for s, t, a in rows], np.int16)
    arr["orders" + tag] = np.asarray(
        [t + [999] * (36 - len(t)) for s, t, a in rows], np.int16
    )
    arr["move" + tag] = np.asarray(
        [a + [28] * (400 - len(a)) for s, t, a in rows], np.uint8
    )
    return len(new), best, min(t[-1] for _, t, a in rows if len(t) == best)


def collect(b):
    d = [
        r
        for f in ["relay", "relay_extra", "relay_final"]
        for r in json.load(open(b / (f + ".json")))["rows"]
        if r["orders"] == 13
    ]
    exe = OUT / ("relay.exe" if os.name == "nt" else "relay")
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-march=native",
            str(SRC / "relay.cpp"),
            "-o",
            str(exe),
        ],
        check=True,
    )
    spec = MAPS[9]
    k = kitchen(initial(spec, 0))
    board = "\n".join(x.replace(" ", ".") for x in spec["grid"])
    source = k.onions[0]
    origin = next(s for s in k.moves if k.first[source][s] == 5)
    # Sample legal starting cells along the central corridor and its approaches.
    path = (31, 40, 49, 50, 51, 52, 22, 13, 13, 13)

    def job(i):
        base = d[i % len(d)]
        s = (origin, path[i % 10] * 4 + 3)
        if (i // 10) % 2:
            s = s[::-1]
        params = base["params"]
        width = 14336
        seed = base["seed"]
        query = (
            f"{k.w} {len(spec['grid'])}\n"
            + board
            + f"\n{width} 400 {seed} {s[0]} {s[1]}\n"
            + " ".join(map(str, params))
            + "\n"
        )
        out = subprocess.check_output(
            [exe], input=query.encode(), env=dict(os.environ, LAB4_RELAY_MODE="2")
        ).decode()
        _, _, _, actions = out.split()
        times = recheck(
            k, s, [int(a) * 6 + int(b) for a, b in zip(actions[::2], actions[1::2])]
        )
        if len(times) == 13:
            return dict(
                start=s,
                orders=13,
                times=times,
                path=actions[: times[-1] * 2],
                idx=9,
                width=width,
                params=params,
                seed=seed,
            )

    with ThreadPoolExecutor(4) as pool:
        jobs = list(pool.map(job, sorted(range(120), key=lambda i: f"m{i}.json")))
    return [r for r in jobs if r]


def spawn(spec, seed):
    if not isinstance(seed, tuple):
        return initial(spec, seed)
    obs = initial(spec, 0)
    w = obs["width"]
    for p, s in zip(obs["players"], seed):
        p["position"] = [s // 4 % w, s // 4 // w]
        p["direction"] = s % 4
    return obs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=ROOT / "logs")
    parser.add_argument("--input", type=Path, default=SRC / "skills.npz")
    parser.add_argument("--output", type=Path, default=OUT / "skills.npz")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    b = args.logs
    record = ROOT / "logs" / "retime.json"
    if args.collect:
        record.write_text(json.dumps(dict(rows=collect(b))))
    rows = [
        r
        for f in ("search", "experience", "relay", "relay_extra", "relay_final")
        for r in json.load(open(b / (f + ".json")))["rows"]
        if r["idx"] == 9 and r["orders"]
    ]
    for r in json.load(open(record))["rows"]:
        r["seed"] = tuple(r["start"])
        rows.append(r)
    old = graph.initial
    try:
        graph.initial = spawn
        _, raw, _ = graph.build((9, rows))
    finally:
        graph.initial = old
    arr = dict(np.load(args.input))
    print(build(9, arr, raw))
    np.savez_compressed(args.output, **arr)
    if args.audit:
        obs = initial(MAPS[9], 0)
        for f in (args.input, args.output):
            print(
                f,
                coverage(
                    kitchen(obs), load_library(f)[tuple(map(tuple, obs["objects"]))], 13
                ),
            )


if __name__ == "__main__":
    main()
