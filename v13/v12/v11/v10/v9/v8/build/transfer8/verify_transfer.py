"""Replay both versions from matching random starts. No private observations."""

from bench import *
import transfer8
import submission


def act(teams, start, k):
    batch = []
    target = list(start)
    result = np.zeros(len(start), int)
    for t in range(400):
        obs = [decode(k, z, t) for z in target]
        ts = time.perf_counter()
        ops = [team.pair(o) for team, o in zip(teams, obs)]
        dt = time.perf_counter() - ts
        batch.append(dt)
        for i, (z, pair) in enumerate(zip(target, ops)):
            target[i], r = step(k, z, *pair)
            result[i] += r
    return dict(
        orders=result.tolist(),
        tail_calls=batch[:5],
        max_batch=max(batch),
        total=sum(batch),
    )


def one(job):
    family, seed, n = job
    spec = generate(family, seed)
    k = kitchen(initial(spec, 0))
    opt = choose(k.vector, model)
    start = [encode(k, initial(spec, i + 3141590 + seed * 100)) for i in range(n)]
    for i, z in enumerate(start):
        if i % 2:
            start[i] = (z[1], z[0]) + z[2:]
    rows = {}
    for mod in [transfer8, exact]:
        rows[mod.__name__] = act([mod.Team(opt) for _ in start], start, k)
    for u, v in zip(rows["transfer8"]["orders"], rows["exact"]["orders"]):
        assert u >= v
    return dict(family=family, seed=seed, grid=spec["grid"], opt=opt, **rows)


if __name__ == "__main__":
    import argparse, hashlib

    p = argparse.ArgumentParser()
    p.add_argument("--first", type=int, default=85500)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="paired")
    a = p.parse_args()
    rows = []
    with cf.ProcessPoolExecutor(a.workers) as pool:
        for t in pool.map(
            one,
            [
                (f, seed, a.n)
                for seed in range(a.first, a.first + a.count)
                for f in FAMILIES
            ],
        ):
            print(
                t["family"],
                t["seed"],
                sum(t["exact"]["orders"]),
                sum(t["transfer8"]["orders"]),
                t["transfer8"]["max_batch"],
                flush=True,
            )
            rows.append(t)
            (D / f"{a.out}.json").write_text(json.dumps(rows))
    print("sha256", hashlib.sha256((D / "transfer8.py").read_bytes()).hexdigest())
