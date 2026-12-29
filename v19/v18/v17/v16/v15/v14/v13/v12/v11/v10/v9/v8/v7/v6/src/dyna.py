"""Generate exploratory trajectories, and verify their raw rewards in Python."""

from offline import ROOT, MAPS
from core import kitchen
from dynamics import initial, encode, step
from coord import connect, load_library
from concurrent.futures import ThreadPoolExecutor
import json, time, subprocess, argparse, os, gzip
import numpy as np

BIN = ROOT / "build" / ("dyna.exe" if os.name == "nt" else "dyna")


def one(job):
    idx, group, n, width, depth, style, name = job
    begin = time.perf_counter()
    m = MAPS[idx]
    o = initial(m, 0)
    k = kitchen(o)
    bank = load_library(ROOT / "reference" / "src" / "skills.npz")[
        tuple(map(tuple, o["objects"]))
    ]
    query = (
        f"{k.w} {len(m['grid'])}\n"
        + "\n".join(row.replace(" ", ".") for row in m["grid"])
        + "\n"
    )
    query += f"{width} {depth} {style} {n} 0\n"
    pos = []
    for i in range(n):
        seed = 1245000 + group * 20000 + idx * 1000 + i
        role = (i // 2) % 2
        o = initial(m, seed)
        if i % 2:
            o["players"].reverse()
        z = encode(k, o)
        joint = connect(k, z, bank)
        a, b = joint[0][role], joint[0][1 - role]
        query += f"{z[role]} {z[1 - role]} {role} {seed} {a} {b}\n"
        pos.append((z, role, seed))
    lines = iter(
        subprocess.check_output([str(BIN)], input=query.encode()).decode().splitlines()
    )
    episodes = []
    plans = []
    for z, i, seed in pos:
        orders, searches, actions, size = next(lines).split()
        start = z
        total = 0
        for a, b in zip(actions[::2], actions[1::2]):
            a, b = int(a), int(b)
            z, r = step(k, z, *((b, a) if i else (a, b)))
            total += r
        assert total == int(orders), (idx, total, orders)
        episodes.append(
            dict(
                orders=total,
                seed=seed,
                role=i,
                pose=start[:2],
                steps=len(actions) // 2,
                actions=actions,
            )
        )
        plans.extend(next(lines) for _ in range(int(size)))
    data = dict(
        idx=idx,
        group=group,
        width=width,
        depth=depth,
        style=style,
        episodes=episodes,
        plans=plans,
        seconds=time.perf_counter() - begin,
    )
    with gzip.open(ROOT / "logs" / f"{name}-{idx}-{group}.json.gz", "wt") as fp:
        json.dump(data, fp, separators=(",", ":"))
    print(
        idx,
        group,
        round(float(np.mean([r["orders"] for r in episodes])), 3),
        len(plans),
        round(data["seconds"], 1),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--depth", type=int, default=114)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--groups", nargs="+", type=int, default=[0])
    p.add_argument("--maps", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--style", type=int, default=0)
    p.add_argument("--name", default="roll")
    a = p.parse_args()
    BIN.parent.mkdir(exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-march=native",
            "-O3",
            str(ROOT / "src/dyna.cpp"),
            "-o",
            str(BIN),
        ],
        check=True,
    )
    start = time.perf_counter()
    with ThreadPoolExecutor(a.workers) as pool:
        list(
            pool.map(
                one,
                [
                    (i, g, a.n, a.width, a.depth, a.style, a.name)
                    for g in a.groups
                    for i in a.maps
                ],
            )
        )
    print("seconds", time.perf_counter() - start)
