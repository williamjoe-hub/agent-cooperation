"""Paired public-board checks for one add-on, isolated from other new controllers."""

from pathlib import Path
import argparse, hashlib, json, sys, os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np

D = Path(__file__).resolve().parent
BOARD = json.loads((D / "kitchen.json").read_bytes())
INFO = json.loads((D / "partners.json").read_bytes())
GROUPS = {1: (1217616, 6), 2: (3771904, 8), 3: (8321573, 6), 4: (5728138, 5)}


class Partner:
    def __init__(self, name, role, seeds):
        self.role = role
        self.rng = [np.random.default_rng(s) for s in seeds]
        self.name = name
        if name in INFO:
            with np.load(D / "partners.npz", allow_pickle=False) as data:
                self.bank = [data[name + "_" + str(t)] for t in range(6)]

    def act(self, k, obs):
        name = self.name
        if name not in INFO:
            from policy_lib import greedy

            return [greedy(o, self.role, r, name) for o, r in zip(obs, self.rng)]
        from likelihood24 import feature, encode_menu
        from dynamics import encode

        cfg = INFO[name]
        kind = cfg["nav"]
        A, a, B, b, C, c = self.bank
        if kind == "pg":
            from policy_lib import feature_tensor

            out = []
            for o, rng in zip(obs, self.rng):
                x = feature_tensor(o, self.role).reshape(-1).astype("f")
                h = np.tanh(x @ A + a)
                y = np.tanh(h @ B + b) @ C + c
                p = np.exp(y - y.max()).astype(float)
                out.append(int(rng.choice(6, p=p / p.sum())))
            return out
        if kind == "direct":
            x = np.asarray(
                [feature(k, encode(k, o), self.role, o["step"]) for o in obs], "f"
            )
        else:
            x, menu = map(
                np.asarray,
                zip(
                    *(
                        encode_menu(k, encode(k, o), self.role, o["step"], kind)
                        for o in obs
                    )
                ),
            )
            x = x.astype("f")
        y = np.maximum(np.maximum(x @ A + a, 0) @ B + b, 0) @ C + c
        if kind != "direct":
            y[:, [0, 1, 2, 3, 5]] -= 2.7
            y[menu < 0] = -1.0e6
        y = y / cfg["temperature"]
        p = np.exp(y - y.max(axis=-1, keepdims=True))
        p = p / p.sum(axis=-1, keepdims=True)
        out = []
        for j, (r, weights) in enumerate(zip(self.rng, p)):
            if r.random() < cfg["noise"]:
                u = int(r.integers(5))
            elif kind == "direct":
                u = min(5, int((weights.cumsum() < r.random()).sum()))
            else:
                lo = np.cumsum(weights, dtype=float)
                u = int(menu[j][np.searchsorted(lo, r.random() * lo[-1], side="right")])
            out.append(u)
        return out


def compare(agent, cls, name, subset):
    from dynamics import decode, encode, initial, step
    from core import kitchen

    start, size = GROUPS[subset]
    seeds = list(range(start, start + size))
    k = kitchen(initial(BOARD, 1))
    result = []
    for enabled in (False, True):
        cls.enabled = enabled
        scores = []
        for i in (0, 1):
            agent.reset([s + 1 + i for s in seeds], i)
            other = Partner(name, 1 - i, [s + 2 - i for s in seeds])
            obs = [initial(BOARD, s) for s in seeds]
            for o in obs[1::2]:
                o["players"].reverse()
            z = [encode(k, o) for o in obs]
            val = [0] * size
            for t in range(400):
                x, y = agent.act_batch(obs), other.act(k, obs)
                if i:
                    x, y = y, x
                for j in range(size):
                    z[j], n = step(k, z[j], x[j], y[j])
                    val[j] += n
                    obs[j] = decode(k, z[j], t + 1)
            scores += val
        result.append(scores)
    return np.asarray(result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path, help="extracted frozen V22-S OJ directory")
    p.add_argument("policy", type=Path, help="lane24.py and accompanying models")
    p.add_argument("--batch", nargs="+", type=int, default=[1, 2, 3], choices=GROUPS)
    p.add_argument(
        "--names", nargs="+", default=list(INFO) + ["balanced", "delivery", "patient"]
    )
    p.add_argument("--save", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    z = a.base / "oj.zip"
    if z.is_file():
        assert (
            hashlib.sha256(z.read_bytes()).hexdigest()
            == "7f1e16c83c18fb7cf8b72f54643f553b903f90d07e4a3e605a6d497b2708f049"
        )
    sys.path[:0] = [str(a.base.resolve()), str(a.policy.resolve())]
    from submission import Agent, Episode
    from dynamics import encode
    import lane24, sense24

    old = Episode.act
    bank = lane24.load(a.policy / "novel.npz")
    net = sense24.load(a.policy / "sense24.npz")

    def act(e, o):
        if not Episode.enabled or e.active:
            return old(e, o)
        if not hasattr(e, "sense24"):
            e.sense24 = sense24.Style(net)
        e.sense24.update(e.k, encode(e.k, o), e.role)
        u = lane24.choose(e, o, old, bank, e.sense24.prob)
        return e.sense24.sent(u)

    Episode.act = act
    loader = np.load

    def lean(path, *args, **opts):
        f = loader(path, *args, **opts)
        if Path(path).name == "actors19.npz":
            f.files = [
                v for v in f.files if not v.startswith("layout") or v == "layout9"
            ]
        if Path(path).name == "service22.npz":
            f.files = [v for v in f.files if not v.startswith("map") or v == "map9"]
        return f

    np.load = lean
    try:
        agent = Agent(a.base)
    finally:
        np.load = loader
    all_rows = {}
    for number in a.batch:
        for name in a.names:
            x = compare(agent, Episode, name, number)
            print(
                number,
                name,
                "orders",
                x.sum(1).tolist(),
                "zero",
                (x == 0).sum(1).tolist(),
                flush=True,
            )
            all_rows[str(number) + "/" + name] = x.tolist()
    x = np.concatenate(list(all_rows.values()), axis=1)
    print(
        "N",
        x.shape[1],
        "orders",
        x.sum(1),
        "zero",
        (x == 0).sum(1),
        "gain",
        round((x[1] - x[0]).mean(), 5),
    )
    if a.verify:
        reference = json.loads((D / "result.json").read_bytes())
        changes = [
            key for key, value in all_rows.items() if reference.get(key) != value
        ]
        if changes:
            raise RuntimeError(
                "Different trajectories or unavailable reference: " + str(changes)
            )
        print("All paired scores reproduced exactly.")
    if a.save:
        a.save.write_text(json.dumps(all_rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
