"""Learn finite-horizon cooperative action values from simulated experience.

The state graph is built exclusively from the public training environments.
Each edge is a verified transition, not a label for a hidden environment.
"""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter
import numpy as np
from offline import MAPS, ROOT
from dynamics import step, encode, initial
from core import kitchen


def swap(z):
    return (z[1], z[0], z[3], z[2], z[4], z[5])


def build(job):
    idx, rows = job
    begin = perf_counter()
    spec = MAPS[idx]
    k = kitchen(initial(spec, 1))
    states = {}
    edges = defaultdict(dict)
    entries = set()

    def index(s):
        return states.setdefault(s, len(states))

    for row in rows:
        z = encode(k, initial(spec, row["seed"]))
        assert list(z[:2]) == row["start"]
        before = True
        for a, b in zip(row["path"][::2], row["path"][1::2]):
            a, b = int(a), int(b)
            nxt, r = step(k, z, a, b)
            edges[index(z)][6 * a + b] = (index(nxt), r)
            reverse = swap(z)
            if a != 5 or b != 5 or step(k, reverse, b, a) == (swap(nxt), r):
                edges[index(reverse)][6 * b + a] = (index(swap(nxt)), r)
            if before and z[2:4] != nxt[2:4]:
                entries.update([z, reverse])
                before = False
            z = nxt
    # Recombine visits by simulating alternate collision-free actions. A
    # successor must have appeared in experience to receive a continuation.
    moves = {
        s: [
            a
            for a, t in enumerate(d[:5])
            if a == 4
            or (
                t != s
                and (
                    s // 4 != t // 4
                    or t // 4 + (-k.w, k.w, 1, -1)[t % 4]
                    in k.pots + k.goals + k.onions + k.plates + k.counters
                )
            )
        ]
        for s, d in k.moves.items()
    }
    for z, i in states.items():
        s, t, u, v, pots, items = z
        tick = tuple(x - 1 if 0 < x <= 20 else x for x in pots)
        for a in moves[s]:
            x = k.moves[s][a]
            for b in moves[t]:
                y = k.moves[t][b]
                if x // 4 == y // 4 or (x // 4 == t // 4 and y // 4 == s // 4):
                    continue
                j = states.get((x, y, u, v, tick, items))
                if j is not None:
                    edges[i][a * 6 + b] = (j, 0)
        for a, b in [*((5, b) for b in moves[t]), *((a, 5) for a in moves[s]), (5, 5)]:
            new, r = step(k, z, a, b)
            if new[2:4] == (u, v):
                continue
            j = states.get(new)
            if j is not None:
                edges[i][a * 6 + b] = (j, r)
    n = len(states)
    flat = [(i, a, j, r) for i in range(n) for a, (j, r) in edges[i].items()]
    src, act, dst, rew = np.asarray(flat, dtype=np.int32).T.copy()
    # Add a zero-valued terminal alternative. For visited states replay
    # Bellman optimality updates in order of increasing remaining horizon.
    value = np.zeros((401, n), np.int32)
    for h in range(1, 401):
        trial = value[h - 1, dst] + (100000 + h) * rew
        np.maximum.at(value[h], src, trial)
    options = []
    info = {}
    for z in sorted(entries):
        i = states[z]
        if value[400, i] == 0:
            continue
        info[i] = int(value[400, i])
    best = max(info.values()) // 100000
    for i in sorted(info, key=info.get, reverse=True):
        if info[i] // 100000 < best - 1:
            continue
        s = list(states)[i]
        last = None
        for h in (400, 398, 395, 392, 388, 384):
            if value[h, i] // 100000 < best - 1:
                continue
            target = int(value[h, i])
            if (
                last
                and last[0] == target // 100000
                and last[1] == target % 100000 - (target // 100000) * h
            ):
                continue
            last = (target // 100000, target % 100000 - (target // 100000) * h)
            actions = []
            deliveries = []
            current = i
            for left in range(h, 0, -1):
                if value[left, current] <= 0:
                    break
                a, (j, r) = next(
                    (a, (j, r))
                    for a, (j, r) in edges[current].items()
                    if value[left, current] == value[left - 1, j] + (100000 + left) * r
                )
                actions.append(a)
                current = j
                deliveries.extend([len(actions)] * r)
            assert len(deliveries) == target // 100000
            options.append((s[:2], deliveries, actions))
    log = dict(
        states=n,
        edges=len(flat),
        candidates=len(options),
        visits=len(rows),
        best_before=max(r["orders"] for r in rows),
        best_after=int(best),
        seconds=perf_counter() - begin,
    )
    print(spec["id"], log, flush=True)
    return idx, options, log


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", nargs="+", default=["search", "experience"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    data = []
    for f in args.logs:
        data += json.loads((ROOT / "logs" / f"{f}.json").read_text())["rows"]
    tasks = [
        (i, [r for r in data if r["idx"] == i and r["orders"]])
        for i in range(len(MAPS))
    ]
    start = perf_counter()
    arrays, summary = {}, {}
    with ProcessPoolExecutor(args.workers) as pool:
        for i, options, stats in pool.map(build, tasks):
            spec = MAPS[i]
            summary[spec["id"]] = stats
            board = initial(spec, 0)["objects"]
            arrays[f"board{i}"] = np.array(board, np.uint8)
            arrays[f"poses{i}"] = np.array([s for s, r, a in options], np.int16)
            rewards = np.full((len(options), 36), 999, np.int16)
            moves = np.full((len(options), 400), 28, np.uint8)
            for j, (_, r, a) in enumerate(options):
                rewards[j, : len(r)] = r
                moves[j, : len(a)] = a
            arrays[f"orders{i}"] = rewards
            arrays[f"move{i}"] = moves
    np.savez_compressed(ROOT / "src" / "skills.npz", **arrays)
    (ROOT / "logs" / "graph.json").write_text(
        json.dumps(dict(time=perf_counter() - start, stats=summary), indent=2)
    )
