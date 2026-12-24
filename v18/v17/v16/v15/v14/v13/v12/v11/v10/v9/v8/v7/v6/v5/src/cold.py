"""Time one independent cold-start process per condition using the frozen ZIP.

Run python src/cold.py --workers 2. Only Agent calls enter the inference
timers. A compact simulator supplies observations outside the timed sections.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from zipfile import ZipFile

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
ZIP = ROOT / "oj.zip"
N, HORIZON, GENERATOR_SEED = 16, 400, 20264
PUBLIC = ("known-multiroom", "known-bottleneck", "counter_circuit")
GENERATED = ("multiroom", "handoff", "ring")
LIMITS = dict(load=30.0, batch=5.0, condition=120.0)


def file_hash(p):
    return sha256(p.read_bytes()).hexdigest()


def worker(artifact):
    job = json.load(sys.stdin)
    role, spec = job["role"], job["spec"]
    sys.path.insert(0, str(artifact))
    start, cpu = perf_counter(), process_time()
    from submission import Agent

    agent = Agent(str(artifact))
    agent.reset(job["agent_seeds"], role)
    load_wall, load_cpu = perf_counter() - start, process_time() - cpu
    for name in ("core", "cross", "dynamics", "coord", "team", "submission"):
        if Path(sys.modules[name].__file__).resolve().parent != artifact:
            raise RuntimeError("Module loaded from outside the frozen package: " + name)
    import numpy as np
    from core import kitchen
    from dynamics import initial, step, encode, decode

    sys.path.insert(1, str(SRC))
    from policy_lib import greedy

    sys.path.pop(1)
    obs = [initial(spec, s) for s in job["env_seeds"]]
    for row in obs[1::2]:
        row["players"].reverse()
    rngs = [np.random.default_rng(s) for s in job["partner_seeds"]]
    wall_times, cpu_times = [], []
    totals = [0] * N
    for t in range(HORIZON):
        start, cpu = perf_counter(), process_time()
        actions = agent.act_batch(obs)
        wall_times.append(perf_counter() - start)
        cpu_times.append(process_time() - cpu)
        if (
            type(actions) is not list
            or len(actions) != N
            or any(type(a) is not int or not 0 <= a <= 5 for a in actions)
        ):
            raise ValueError((spec["id"], t, "invalid action batch"))
        if t == 0:
            k = kitchen(obs[0])
            states = [encode(k, ob) for ob in obs]
        for i, action in enumerate(actions):
            other = greedy(obs[i], 1 - role, rngs[i], "balanced")
            pair = (other, action) if role else (action, other)
            states[i], reward = step(k, states[i], *pair)
            totals[i] += reward
            if t + 1 < HORIZON:
                obs[i] = decode(k, states[i], t + 1)

    def stats(load, times):
        return dict(
            load=load,
            first_batch=times[0],
            batch=max(times),
            peak_step=times.index(max(times)),
            p95=float(np.percentile(times, 95)),
            condition=sum(times),
        )

    result = dict(
        **job,
        orders=totals,
        mean_orders=sum(totals) / N,
        wall=stats(load_wall, wall_times),
        cpu=stats(load_cpu, cpu_times),
    )
    print(json.dumps(result))


def run(workers):
    from arena.common import read_json, write_json
    from arena.maps import generate
    from freeze import manifest

    public = {m["id"]: m for m in read_json(ROOT / "public-maps.json")}
    maps = [public[m] for m in PUBLIC] + [
        generate(f, GENERATOR_SEED) for f in GENERATED
    ]
    jobs = []
    for idx, spec in enumerate(maps):
        base = 885000 + 1000 * idx
        jobs.append(
            dict(
                spec=spec,
                role=idx % 2,
                env_seeds=list(range(base, base + N)),
                agent_seeds=list(range(base + 100, base + 100 + N)),
                partner_seeds=list(range(base + 200, base + 200 + N)),
            )
        )
    env = dict(
        os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    origin = file_hash(ZIP)
    begin = perf_counter()
    with TemporaryDirectory(prefix="kitchen-cold-") as tmp:
        path = Path(tmp).resolve()
        with ZipFile(ZIP) as archive:
            if sorted(archive.namelist()) != manifest() or any(
                archive.read(p) != (SRC / p).read_bytes() for p in manifest()
            ):
                raise ValueError("Archive differs from src")
            archive.extractall(path)

        def test(job):
            out = subprocess.check_output(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    str(SRC / "cold.py"),
                    "--worker",
                    str(path),
                ],
                input=json.dumps(job).encode(),
                cwd=path,
                env=env,
            )
            result = json.loads(out)
            print(job["spec"]["id"], result["wall"], flush=True)
            return result

        with ThreadPoolExecutor(workers) as pool:
            rows = list(pool.map(test, jobs))
    if origin != file_hash(ZIP):
        raise ValueError("Archive changed during benchmark")
    maxima = {
        clock: {label: max(r[clock][label] for r in rows) for label in LIMITS}
        for clock in ("wall", "cpu")
    }
    alerts = [
        (r["spec"]["id"], label, r["wall"][label])
        for r in rows
        for label in LIMITS
        if r["wall"][label] > LIMITS[label]
    ]
    report = dict(
        archive_sha256=origin,
        python=platform.python_version(),
        platform=platform.platform(),
        script_sha256=file_hash(SRC / "cold.py"),
        generator_seed=GENERATOR_SEED,
        batch_size=N,
        horizon=HORIZON,
        partner="balanced",
        swap_odd=True,
        workers=workers,
        measurement="Seconds; fresh Python process per map. Load includes import, Agent and reset. "
        "Inference excludes compact dynamics and partner. Wall may include other jobs. "
        "BLAS threads limited to one; no CPU quota enforced.",
        limits=LIMITS,
        maxima=maxima,
        wall_alerts=alerts,
        rows=rows,
        elapsed=perf_counter() - begin,
    )
    write_json(ROOT / "logs" / "cold.json", report)
    print("maxima", maxima, "alerts", alerts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.worker is not None:
        worker(args.worker)
    else:
        run(args.workers)
