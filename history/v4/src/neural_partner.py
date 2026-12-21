"""Separate stochastic imitation partner for local testing. Never used by submission.

Run: python src/neural_partner.py --workers 3
Test: python src/neural_partner.py --test-only --workers 3
"""

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import time, hashlib, json, argparse
import numpy as np

from core import kitchen, Controller
from dynamics import initial, encode, decode, step

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "logs"
WEIGHTS = "neural_partner.npz"
NEUTRAL = [0.0] * 9


def feature(k, z, i, t):
    """First steps to several independent candidate tasks; no teacher action."""
    s, r, h, g, pots, items = z[i], z[1 - i], z[2 + i], z[3 - i], z[4], z[5]
    loose = dict(items)
    dist = k.dist
    here = s in k.feed
    f = [i, float(here), bool(k.bridge), k.ring, t > 365]
    for held in (h, g):
        f.extend([held == x for x in (1, 3, 5, 9)])
    for p in (pots + (24,))[:2]:
        f.extend((p == 0, p == 21, p == 22, p == 23, p <= 20, min(20, p) / 20))
    f.extend(
        (
            sum(hh == 3 for c, hh in items) / 3,
            any(hh == 5 for c, hh in items),
            any(hh == 9 for c, hh in items),
            len(items) / 4,
            max(pots) > 20,
            min(pots) <= 20,
        )
    )
    f.extend(n // 4 == r // 4 for n in k.moves[s][:4])
    f.extend(n // 4 != s // 4 for n in k.moves[s][:4])
    f.extend(s % 4 == d for d in range(4))

    def add(candidates, wait=0):
        if not candidates:
            f.extend(NEUTRAL)
            return
        _, c = min(candidates)
        a = k.first[c][s]
        f.extend((1, dist[c][s] / 12, wait / 20))
        f.extend(a == d for d in range(6))

    def closest(cs):
        add([(dist[c][s], c) for c in cs if s in dist[c]])

    closest(k.onions)
    closest(k.plates)
    closest(k.goals)
    for typ in (3, 5, 9):
        closest(c for c, v in items if v == typ)
    closest(c for c in k.counters if c not in loose)
    add(
        [
            (dist[c][s] + 0.9 * k.relay[c], c)
            for c in k.bridge
            if c not in loose and s in dist[c]
        ]
    )
    fill = [(p, m) for p, m in zip(k.pots, pots) if m > 20 and s in dist[p]]
    cook = [(p, m) for p, m in zip(k.pots, pots) if m <= 20 and s in dist[p]]
    closest(p for p, _ in fill)
    add([(dist[p][s] + (m - 21) * 5, p) for p, m in fill])
    add([(max(dist[p][s], m + 1) + 0.12 * m, p) for p, m in cook], min(pots))
    add([(dist[p][s], p) for p, m in cook], min(pots))
    return f


def softmax(x):
    p = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def forward(xs, weights):
    A, a, B, b, C, c = weights
    h = np.maximum(xs @ A + a, 0)
    g = np.maximum(h @ B + b, 0)
    return h, g, g @ C + c


def fit(xs, ys, seed, epochs, batch=512):
    rng = np.random.default_rng(seed)
    weights = []
    for a, b in ((xs.shape[1], 80), (80, 48), (48, 6)):
        weights.extend(
            [rng.normal(0, np.sqrt(2 / a), (a, b)).astype("f"), np.zeros(b, "f")]
        )
    m = [np.zeros_like(w) for w in weights]
    v = [np.zeros_like(w) for w in weights]
    trace = []
    n = 0
    for epoch in range(epochs):
        ids = rng.permutation(len(xs))
        rate = 0.0025 * (1 - 0.75 * epoch / epochs)
        hits = 0
        loss = 0.0
        for start in range(0, len(xs), batch):
            idx = ids[start : start + batch]
            x = xs[idx]
            y = ys[idx]
            u, g, logits = forward(x, weights)
            p = softmax(logits)
            hits += int((p.argmax(1) == y).sum())
            ix = (np.arange(len(y)), y)
            loss -= float(np.log(np.maximum(p[ix], 1e-10)).sum())
            p[ix] -= 1
            p /= len(y)
            dg = (p @ weights[4].T) * (g > 0)
            du = (dg @ weights[2].T) * (u > 0)
            grads = (x.T @ du, du.sum(0), u.T @ dg, dg.sum(0), g.T @ p, p.sum(0))
            n += 1
            for w, grad, mo, va in zip(weights, grads, m, v):
                mo *= 0.9
                mo += 0.1 * grad
                va *= 0.999
                va += 0.001 * grad * grad
                w -= (
                    rate
                    * np.sqrt(1 - 0.999**n)
                    / (1 - 0.9**n)
                    * mo
                    / (np.sqrt(va) + 1e-8)
                )
        trace.append(
            dict(
                epoch=epoch + 1,
                train_accuracy=hits / len(xs),
                train_cross_entropy=loss / len(xs),
            )
        )
        print(trace[-1], flush=True)
    return weights, trace


def gather(task):
    idx, spec, episodes, seed = task
    xs = np.empty((episodes * 800, 151), "f")
    ys = np.empty(episodes * 800, "i")
    records = []
    n = 0
    for j in range(episodes):
        start = seed + idx * 1000 + j
        rng = np.random.default_rng(start)
        ob = initial(spec, start)
        if j % 2:
            ob["players"].reverse()
        k = kitchen(ob)
        z = encode(k, ob)
        option = (2, 3, 4, 5, 0, 2, 3, 5)[j % 8]
        expert = Controller(option, True, True, start)
        total = 0
        for t in range(400):
            acts = expert.pair(ob)
            for i in (0, 1):
                xs[n] = feature(k, z, i, t)
                ys[n] = acts[i]
                n += 1
                if rng.random() < 0.11:
                    acts[i] = int(rng.integers(6))
            z, r = step(k, z, *acts)
            total += r
            ob = decode(k, z, t + 1)
        records.append(
            dict(
                map=spec["id"],
                seed=start,
                option=option,
                swapped=j % 2,
                orders=total,
                steps=400,
            )
        )
    print(spec["id"], n, "demonstrations", flush=True)
    return xs, ys, records


class Neural:
    """Frozen, stochastic behavioral clone; root may be the project or src directory."""

    def __init__(self, root=ROOT, temperature=0.90, noise=0.035):
        path = Path(root)
        if path.name == "src":
            path = path.parent
        if not path.is_file():
            path = path / "logs" / WEIGHTS
        with np.load(path, allow_pickle=False) as f:
            self.weights = [f[f"w{i}"] for i in range(6)]
        self.temperature = temperature
        self.noise = noise

    def reset(self, seeds, role):
        self.role = role
        self.rng = [np.random.default_rng(int(s)) for s in seeds]
        self.ks = [None] * len(seeds)

    def act_batch(self, observations):
        assert len(observations) == len(self.rng)
        values = []
        for i, o in enumerate(observations):
            if self.ks[i] is None:
                self.ks[i] = kitchen(o)
            k = self.ks[i]
            values.append(feature(k, encode(k, o), self.role, o["step"]))
        logits = forward(np.asarray(values, "f"), self.weights)[-1]
        probs = softmax(logits / self.temperature)
        return [
            int(r.integers(5))
            if r.random() < self.noise
            else min(5, int((p.cumsum() < r.random()).sum()))
            for r, p in zip(self.rng, probs)
        ]


def test(task):
    idx, spec, n, temp, noise = task
    seeds = [791000 + idx * 1000 + i for i in range(n)]
    actors = [Neural(ROOT, temp, noise) for _ in range(2)]
    for i, a in enumerate(actors):
        a.reset([s + 100 * (i + 1) for s in seeds], i)
    obs = [initial(spec, s) for s in seeds]
    for o in obs[1::2]:
        o["players"].reverse()
    k = kitchen(obs[0])
    states = [encode(k, o) for o in obs]
    orders = np.zeros(n, int)
    for t in range(400):
        actions = [a.act_batch(obs) for a in actors]
        for j, z in enumerate(states):
            states[j], r = step(k, z, actions[0][j], actions[1][j])
            orders[j] += r
            obs[j] = decode(k, states[j], t + 1)
    print(spec["id"], round(orders.mean(), 3), orders.tolist(), flush=True)
    return dict(
        map=spec["id"],
        family=spec["family"],
        env_seeds=seeds,
        orders=orders.tolist(),
        mean=float(orders.mean()),
        zeros=int((orders == 0).sum()),
    )


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=458100)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--test-n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.90)
    ap.add_argument("--noise", type=float, default=0.035)
    ap.add_argument("--test-only", action="store_true")
    args = ap.parse_args()
    maps = json.loads((ROOT / "public-maps.json").read_bytes())
    DATA.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        if not args.test_only:
            tic = time.perf_counter()
            data = list(
                pool.map(
                    gather, [(idx, m, args.n, args.seed) for idx, m in enumerate(maps)]
                )
            )
            xs = np.concatenate([x for x, y, r in data])
            ys = np.concatenate([y for x, y, r in data])
            weights, trace = fit(xs, ys, args.seed, args.epochs)
            np.savez(DATA / WEIGHTS, **{f"w{i}": w for i, w in enumerate(weights)})
            record = dict(
                config=vars(args),
                source="v1 Controller, injected exploration p=0.11 per player",
                inputs=xs.shape[1],
                examples=len(xs),
                episodes=[row for x, y, r in data for row in r],
                trajectory_steps=len(xs) // 2,
                seconds=time.perf_counter() - tic,
                trace=trace,
                sha256={
                    f: sha(ROOT / f)
                    for f in [
                        "src/neural_partner.py",
                        "src/dynamics.py",
                        "src/core.py",
                        "public-maps.json",
                        "logs/" + WEIGHTS,
                    ]
                },
            )
            (DATA / "neural_training.json").write_text(json.dumps(record, indent=2))
        tic = time.perf_counter()
        rows = list(
            pool.map(
                test,
                [
                    (idx, m, args.test_n, args.temperature, args.noise)
                    for idx, m in enumerate(maps)
                ],
            )
        )
        families = {
            f: float(np.mean([r["mean"] for r in rows if r["family"] == f]))
            for f in sorted(set(r["family"] for r in rows))
        }
        result = dict(
            config=vars(args),
            simulator="compact",
            rows=rows,
            means=families,
            aggregate=float(np.mean(list(families.values()))),
            zeros=sum(r["zeros"] for r in rows),
            sha256=sha(DATA / WEIGHTS),
            seconds=time.perf_counter() - tic,
        )
        print(families, result["aggregate"], result["zeros"])
        (DATA / "neural_selftest.json").write_text(json.dumps(result, indent=2))
