"""Shorten verified public trajectories while retaining original pickup sequences."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from offline import ROOT, MAPS, SRC
from core import kitchen
from dynamics import initial, step
import subprocess, argparse, numpy as np, time, json, os

exe = ROOT / "build" / ("reschedule.exe" if os.name == "nt" else "reschedule")


def pathinfo(k, poses, cmds):
    z = (*poses, 1, 1, tuple(23 for _ in k.pots), ())
    events = [[], []]
    last = {}
    times = []
    for t, x in enumerate(cmds):
        nxt, r = step(k, z, *divmod(x, 6))
        times.extend([t + 1] * r)
        for i in range(2):
            if z[2 + i] == nxt[2 + i]:
                continue
            c = z[i] // 4 + (-k.w, k.w, 1, -1)[z[i] % 4]
            if c in k.counters:
                if events[i] and last.get(c) == i and events[i][-1][0] == c:
                    events[i].pop()
                    last.pop(c)
                    continue
                last[c] = i
            events[i].append((c, nxt[2 + i]))
        z = nxt
    for i in range(2):
        while events[i] and events[i][-1][0] in (k.plates + k.onions):
            events[i].pop()
    return times, events


def solve(job):
    idx, width, count, precision = job
    start = time.perf_counter()
    m = MAPS[idx]
    k = kitchen(initial(m, 1))
    g = m["grid"]
    params, npz = [], np.load(ROOT / "v4/src/skills.npz")
    seen = set()
    all_entries = []
    for poses, ords, seq in zip(
        *(npz[f"{c}{idx}"].tolist() for c in ("poses", "orders", "move"))
    ):
        times = [x for x in ords if x < 999]
        all_entries.append((poses, times, seq[: times[-1]]))
    quota = max(len(v[1]) for v in all_entries)
    for poses, times, seq in sorted(all_entries, key=lambda x: x[1][-1]):
        if len(times) != quota:
            continue
        orig, ev = pathinfo(k, poses, seq)
        assert orig == times
        sig = tuple(sorted(tuple(l) for l in ev))
        if sig in seen:
            continue
        seen.add(sig)
        test = [poses]
        left = (
            [p for p in k.dist[ev[0][0][0]] if k.dist[ev[0][0][0]][p] == 1]
            if ev[0]
            else []
        )
        right = (
            [p for p in k.dist[ev[1][0][0]] if k.dist[ev[1][0][0]][p] == 1]
            if ev[1]
            else []
        )
        if left and right and left[0] // 4 != right[0] // 4:
            test.append([left[0], right[0]])
        for s in test:
            params.append((s, ev, times[-1]))
        if len(seen) >= count:
            break
    payload = (
        f"{k.w} {len(g)}\n"
        + "\n".join(row.replace(" ", ".") for row in g)
        + f"\n{width} {precision} {len(params)}\n"
    )
    for s, ev, stop in params:
        payload += str(stop) + " "
        for j in (0, 1):
            payload += (
                f"{s[j]} {len(ev[j])} " + " ".join(f"{c} {v}" for c, v in ev[j]) + " "
            )
        payload += "\n"
    out = subprocess.check_output([exe], input=payload.encode()).decode().splitlines()
    rows = []
    for (s, ev, stop), p in zip(params, out, strict=True):
        if p == "-":
            continue
        cmds = [int(a) * 6 + int(b) for a, b in zip(p[::2], p[1::2])]
        times, _ = pathinfo(k, s, cmds)
        if len(times) != quota:
            continue
        rows.append(
            dict(
                start=s, orders=quota, times=times, path=p[: 2 * times[-1]], before=stop
            )
        )
    rows.sort(key=lambda x: x["times"][-1])
    result = dict(
        index=idx,
        width=width,
        count=count,
        unique=len(seen),
        attempts=len(params),
        quota=quota,
        entries=rows,
        seconds=time.perf_counter() - start,
    )
    print(
        idx,
        len(params),
        len(rows),
        [(r["before"], r["times"][-1]) for r in rows[:5]],
        round(result["seconds"], 2),
        flush=True,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--width", type=int, default=112)
    p.add_argument("--count", type=int, default=46)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--precision", type=int, default=1)
    p.add_argument("--name", default="schedules")
    p.add_argument("--maps", type=int, nargs="+", default=[7, 9, 6, 5, 8])
    p.add_argument("--compile", action="store_true")
    a = p.parse_args()
    if not exe.exists() or a.compile:
        subprocess.run(
            ["g++", "-O3", "-std=c++17", str(SRC / "reschedule.cpp"), "-o", str(exe)],
            check=True,
        )
    with ThreadPoolExecutor(a.workers) as pool:
        results = list(
            pool.map(solve, [(i, a.width, a.count, a.precision) for i in a.maps])
        )
    (ROOT / "logs" / f"{a.name}.json").write_text(json.dumps(results))
