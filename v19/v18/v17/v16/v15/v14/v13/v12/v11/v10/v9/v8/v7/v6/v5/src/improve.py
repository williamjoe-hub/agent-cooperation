"""Local changes to the order of complete carrying tasks, followed by joint search."""

import argparse, time, subprocess, random, json, numpy as np, itertools
from concurrent.futures import ThreadPoolExecutor
from reschedule import pathinfo, exe, ROOT, SRC, MAPS, initial, kitchen
from pathlib import Path


def jobs(events):
    chunk = []
    for action in events:
        chunk.append(action)
        if action[1] == 1:
            yield tuple(chunk)
            chunk = []


def perturb(ev, rng, k):
    seq = [list(jobs(l)) for l in ev]
    i = rng.randrange(2)
    l = seq[i]
    x = rng.randrange(len(l))
    y = min(len(l) - 1, max(0, x + rng.choice([-5, -3, -2, -1, 1, 2, 3, 4])))
    mode = rng.randrange(7)
    if mode < 3:
        l.insert(y, l.pop(x))
    elif mode == 3:
        a = seq[1 - i]
        p = min(len(a) - 1, max(0, round(x * len(a) / len(l)) + rng.randint(-2, 2)))
        a[p], l[x] = l[x], a[p]
    elif mode == 4:
        a = seq[1 - i]
        p = min(len(a) - 1, max(0, round(x * len(a) / len(l)) + rng.randint(-2, 2)))
        a.insert(p, l.pop(x))
    elif mode == 5:
        picks = [j for j, w in enumerate(l) if w[-1][0] in k.pots]
        if len(picks) < 2:
            return ev
        j, h = rng.sample(picks, 2)
        l[j], l[h] = l[j][:-1] + l[h][-1:], l[h][:-1] + l[j][-1:]
    else:
        cells = set(c for events in ev for c, h in events if c in k.counters)
        if len(cells) > 1:
            c, d = rng.sample(sorted(cells), 2)
            return tuple(
                tuple((d if a == c else c if a == d else a, b) for a, b in s)
                for s in ev
            )
    return tuple(tuple(itertools.chain(*rows)) for rows in seq)


def batch(k, g, width, params):
    payload = (
        f"{k.w} {len(g)}\n"
        + "\n".join(row.replace(" ", ".") for row in g)
        + f"\n{width} 1 {len(params)}\n"
    )
    for s, ev, stop in params:
        payload += str(stop) + " "
        for j in (0, 1):
            payload += (
                f"{s[j]} {len(ev[j])} " + " ".join(f"{c} {v}" for c, v in ev[j]) + " "
            )
        payload += "\n"
    return subprocess.check_output([exe], input=payload.encode()).decode().splitlines()


def improve(idx, seed, iterations, size, width):
    start = time.perf_counter()
    rng = random.Random(seed)
    m = MAPS[idx]
    k = kitchen(initial(m, 1))
    g = m["grid"]
    data = np.load(ROOT / "v4/src/skills.npz")
    rows = []
    seen = set()
    results = []
    best = int((data[f"orders{idx}"] < 999).sum(1).max())
    for poses, ords, seq in zip(
        *(data[f"{c}{idx}"].tolist() for c in ("poses", "orders", "move"))
    ):
        if ords[best - 1] == 999:
            continue
        times, e = pathinfo(k, poses, seq[: ords[best - 1]])
        ev = tuple(map(tuple, e))
        sig = tuple(sorted(ev))
        if sig in seen:
            continue
        seen.add(sig)
        rows.append((tuple(poses), ev, times[-1]))
    sortkey = lambda r: r[-1]
    rows.sort(key=sortkey)
    old = rows[0][-1]
    seen.clear()
    for epoch in range(iterations):
        params = []
        for _ in range(size * 40):
            s, ev, stop = rng.choice(rows[: rng.choice([1, 3, 8, 20])])
            for n in range(rng.choice([1, 1, 1, 2, 3])):
                ev = perturb(ev, rng, k)
            if ev in seen or not all(ev):
                continue
            if rng.random() < 0.4:
                a, b = [next(iter(k.dist[w[0][0]])) for w in ev]
                if a // 4 != b // 4:
                    s = (a, b)
                elif a // 4 == b // 4:
                    near = rng.choice(
                        [
                            v
                            for v in k.dist[ev[0][0][0]]
                            if v // 4 != a // 4 and k.dist[ev[0][0][0]][v] <= 4
                        ]
                    )
                    s = rng.choice([(a, near), (near, a)])
            seen.add(ev)
            params.append((s, ev, min(400, rows[0][-1] + 5)))
            if len(params) >= size:
                break
        out = batch(k, g, width, params)
        for (s, ev, stop), p in zip(params, out, strict=True):
            if p == "-":
                continue
            cmds = [int(a) * 6 + int(b) for a, b in zip(p[::2], p[1::2])]
            times, ev2 = pathinfo(k, s, cmds)
            if len(times) != best:
                continue
            rows.append((s, tuple(map(tuple, ev2)), times[-1]))
            if times[-1] <= old:
                results.append(
                    dict(start=s, orders=best, times=times, path=p[: times[-1] * 2])
                )
        rows.sort(key=sortkey)
        if epoch % 5 == 0:
            print(
                idx,
                seed,
                epoch,
                len(results),
                rows[0][-1],
                round(time.perf_counter() - start, 2),
                flush=True,
            )
        if not params:
            break
    results.sort(key=lambda r: r["times"][-1])
    elapsed = round(time.perf_counter() - start, 3)
    print("done", idx, seed, len(results), rows[0][-1], elapsed, flush=True)
    return dict(
        index=idx, seed=seed, entries=results[:56], count=len(seen), time=elapsed
    )


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--seed", type=int, default=20)
    pa.add_argument("--iter", type=int, default=18)
    pa.add_argument("--size", type=int, default=128)
    pa.add_argument("--width", type=int, default=72)
    pa.add_argument("--maps", type=int, nargs="+", default=[7, 9, 7, 9, 7, 9])
    pa.add_argument("--name", default="improve")
    args = pa.parse_args()
    with ThreadPoolExecutor(len(args.maps)) as pool:
        tasks = [
            pool.submit(improve, i, args.seed + j, args.iter, args.size, args.width)
            for j, i in enumerate(args.maps)
        ]
        data = [f.result() for f in tasks]
    (ROOT / "logs" / f"{args.name}.json").write_text(
        json.dumps(dict(args=vars(args), results=data))
    )
