from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess, json, time, argparse, os
import numpy as np
from core import kitchen
from dynamics import initial, encode, step

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
MAPS = json.loads((ROOT / "public-maps.json").read_text())
BIN = ROOT / "build" / ("search.exe" if os.name == "nt" else "search")


def compile_search():
    BIN.parent.mkdir(exist_ok=True)
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-march=native",
            str(SRC / "search.cpp"),
            "-o",
            str(BIN),
        ],
        check=True,
    )


def one(job):
    idx, width, seed, params = job
    spec = MAPS[idx]
    obs = initial(spec, seed)
    k = kitchen(obs)
    s0, s1, *_ = encode(k, obs)
    board = "\n".join(line.replace(" ", ".") for line in spec["grid"])
    query = (
        f"{k.w} {obs['height']}\n{board}\n{width} 400 {seed} {s0} {s1}\n"
        + " ".join(map(str, params))
        + "\n"
    )
    out = subprocess.check_output([str(BIN)], input=query.encode()).decode()
    reward, area, expanded, path = out.split()
    actions = list(map(int, path))
    z = encode(k, obs)
    score = 0
    delivers = []
    for t, (a, b) in enumerate(zip(actions[::2], actions[1::2])):
        z, r = step(k, z, a, b)
        score += r
        delivers.extend([t] * r)
    assert score == int(reward), (idx, seed, score, reward)
    return dict(
        idx=idx,
        seed=seed,
        width=width,
        params=params,
        orders=score,
        area=int(area),
        expanded=int(expanded),
        start=[s0, s1],
        delivers=delivers,
        path=path,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--name", default="search")
    p.add_argument("--skip-compile", action="store_true")
    a = p.parse_args()
    if not a.skip_compile:
        compile_search()
    t = time.perf_counter()
    jobs = []
    for j in range(a.offset, a.n + a.offset):
        for i in range(len(MAPS)):
            rng = np.random.default_rng([i, j, 9941])
            params = [0.20, 0.20, 0.16, 0.076, 0.012, 0.03, 0.00015, 0.09]
            if j:
                params = rng.uniform(
                    [0.158, 0.115, 0.125, 0.055, 0.006, 0.006, 0, 0.048],
                    [0.223, 0.298, 0.226, 0.132, 0.019, 0.055, 0.00035, 0.160],
                ).tolist()
            jobs.append((i, a.width, j + 7123, params))
    rows = []
    with ThreadPoolExecutor(a.workers) as pool:
        for r in pool.map(one, jobs):
            print(
                r["idx"],
                r["orders"],
                r["delivers"],
                round(time.perf_counter() - t, 1),
                flush=True,
            )
            rows.append(r)
    (ROOT / "logs" / f"{a.name}.json").write_text(
        json.dumps(dict(rows=rows, seconds=time.perf_counter() - t))
    )


if __name__ == "__main__":
    main()
