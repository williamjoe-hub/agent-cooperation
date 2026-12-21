from offline import ROOT, MAPS
from concurrent.futures import ThreadPoolExecutor
import subprocess, time, argparse, json, gzip, os
import numpy as np
from dynamics import initial

BIN = ROOT / "build" / ("context6.exe" if os.name == "nt" else "context6")


def one(job):
    idx, a = job
    begin = time.perf_counter()
    lines = []
    episodes = 0
    orders = 0
    steps = 0
    for name in a.logs:
        for path in sorted((ROOT / "logs").glob(f"{name}-{idx}-*.json.gz")):
            with gzip.open(path, "rt") as f:
                d = json.load(f)
            lines.extend(f"{d['style']} {line}" for line in d["plans"])
            episodes += len(d["episodes"])
            steps += sum(r["steps"] for r in d["episodes"])
            orders += sum(r["orders"] for r in d["episodes"])
    assert len(lines)
    m = MAPS[idx]
    g = m["grid"]
    query = (
        f"{len(g[0])} {len(g)}\n" + "\n".join(row.replace(" ", ".") for row in g) + "\n"
    )
    query += f"{len(lines)} 2 {a.discount} {a.expand}\n" + "\n".join(lines) + "\n"
    dst = ROOT / "build" / f"values{idx}.bin"
    result = subprocess.check_output(
        [str(BIN), str(dst), str(a.partner)], input=query.encode()
    ).decode()
    data = np.fromfile(
        dst, dtype=[("key", "<u8"), ("q", "<f4"), ("a", "u1"), ("_", "V3")]
    )
    previous = np.fromfile(str(dst) + ".prev", dtype=data.dtype)
    previous = previous[np.argsort(previous["key"])]
    np.savez(
        ROOT / "build" / f"{a.name}_{idx}_prev.npz",
        key=previous["key"],
        q=previous["q"],
    )
    data = data[np.argsort(data["key"])]
    key = data["key"]
    assert np.all(key[1:] > key[:-1])
    board = initial(m, 0)["objects"]
    arrays = {
        f"board{idx}": np.asarray(board, dtype="u1"),
        f"key{idx}": key,
        f"q{idx}": data["q"].astype("<f2"),
        f"a{idx}": data["a"],
    }
    stats = dict(
        episodes=episodes,
        joint_steps=steps,
        orders=orders,
        states=len(data),
        graph=list(map(int, result.split())),
        max=float(data["q"].max()),
        seconds=time.perf_counter() - begin,
    )
    print(idx, stats, flush=True)
    return arrays, stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--expand", type=int, default=1)
    p.add_argument("--discount", type=float, default=0.982)
    p.add_argument("--logs", nargs="+", default=["roll"])
    p.add_argument("--name", default="values")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--partner", type=int, choices=(1, 2), required=True)
    a = p.parse_args()
    BIN.parent.mkdir(exist_ok=True)
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-march=native",
            "-O3",
            str(ROOT / "src/context6.cpp"),
            "-o",
            str(BIN),
        ],
        check=True,
    )
    start = time.perf_counter()
    arrays = {}
    stats = {}
    with ThreadPoolExecutor(a.workers) as pool:
        for i, (ar, st) in enumerate(pool.map(one, [(i, a) for i in range(10)])):
            stats[MAPS[i]["id"]] = st
            arrays.update(ar)
    np.savez_compressed(
        ROOT / ("build" if a.audit else "src") / f"{a.name}.npz", **arrays
    )
    (ROOT / ("build" if a.audit else "logs") / f"{a.name}.json").write_text(
        json.dumps(
            dict(config=vars(a), seconds=time.perf_counter() - start, maps=stats),
            indent=2,
        )
    )
    print(time.perf_counter() - start)
