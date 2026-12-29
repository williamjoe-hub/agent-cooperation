"""Before the V5 changes: use the frozen V4 Agent to score alternative response weights."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v4" / "src"))
from concurrent.futures import ProcessPoolExecutor
import time, json, os, importlib.util, argparse

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from dynamics import step, initial, encode, decode
from core import kitchen
from policy_lib import greedy
from strangers import NoisyCook, previous_agent
from submission import Agent
from responder import load_values
from arena.maps import FAMILIES, generate

ROOT = Path(__file__).resolve().parents[1]


def previous():
    p = ROOT / "reference" / "src"
    s = importlib.util.spec_from_file_location("oldsub", p / "submission.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m.Agent(p)


class Exploration(Agent):
    """Full state coverage during expert selection, before fitting gate.npz."""

    def __init__(self, root):
        from coord import load_library

        self.table = load_values(root / "values.npz")
        self.library = load_library(root / "skills.npz")
        with np.load(root / "model.npz", allow_pickle=False) as f:
            self.base = dict(f)
        with np.load(root / "response.npz", allow_pickle=False) as f:
            self.response = dict(f)


def run(job):
    spec, args = job
    agent = (Exploration if args.tune else Agent)(ROOT / "v4" / "src")
    if args.values:
        agent.table = load_values(ROOT / "src" / (args.values or "values.npz"))
    old = previous()
    result = {}
    for style in args.styles:
        scores = {}
        for mode in args.modes:
            start = time.perf_counter()
            acts = [0] * 3
            orders = []
            used = 0
            for i in range(args.n):
                role = (i // 2) % 2
                seed = i + args.seed
                rng = np.random.default_rng(seed + 7124)
                obs = initial(spec, seed)
                if i % 2:
                    obs["players"].reverse()
                k = kitchen(obs)
                z = encode(k, obs)
                agent.reset([seed], role)
                old.reset([seed], role)
                other = None
                if style == "neural":
                    from neural_partner import Neural

                    other = Neural(ROOT)
                    other.reset([seed + 1], 1 - role)
                if style in ("noisy", "v1"):
                    other = NoisyCook() if style == "noisy" else previous_agent()
                    other.reset([seed + 1], 1 - role)
                total = 0
                trial = agent if mode >= 0 else old
                for t in range(400):
                    tic = time.perf_counter()
                    a = trial.act_batch([obs])[0]
                    if mode >= 0 and t == 0:
                        trial.sessions[0].response.mode = mode
                    used += time.perf_counter() - tic
                    if other:
                        b = other.act_batch([obs])[0]
                    elif style == "idle":
                        b = 4
                    elif style == "random":
                        b = int(rng.integers(6))
                    elif style == "weak":
                        b = (
                            int(rng.integers(6))
                            if rng.random() < 0.26
                            else greedy(obs, 1 - role, rng, "balanced")
                        )
                    else:
                        b = greedy(obs, 1 - role, rng, style)
                    z, r = step(k, z, *((b, a) if role else (a, b)))
                    total += r
                    obs = decode(k, z, t + 1)
                if mode >= 0:
                    acts = [
                        a + b
                        for a, b in zip(acts, trial.sessions[0].response.selections)
                    ]
                orders.append(total)
            scores[str(mode)] = dict(
                mean=np.mean(orders),
                orders=orders,
                acts=[round(a / args.n, 1) for a in acts],
                cpu=round(used, 3),
                time=round(time.perf_counter() - start, 3),
            )
        print(
            spec["id"],
            style,
            [(m, d["mean"], d["acts"], d["cpu"]) for m, d in scores.items()],
            flush=True,
        )
        result[style] = scores
    return dict(spec=spec, raw=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--seed", type=int, default=84943)
    p.add_argument("--styles", nargs="+", default=["balanced"])
    p.add_argument("--modes", type=int, nargs="+", default=[-1, 1])
    p.add_argument("--maps", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--gen", nargs="+", type=int)
    p.add_argument("--values")
    p.add_argument("--tune", action="store_true")
    p.add_argument("--name", default="sweep")
    args = p.parse_args()
    maps = json.loads((ROOT / "public-maps.json").read_bytes())
    if args.gen:
        maps = [generate(f, s) for f in FAMILIES for s in args.gen]
    start = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        rr = list(pool.map(run, [(maps[i], args) for i in args.maps]))
    summary = {}
    for s in args.styles:
        summary[s] = {}
        for mode in args.modes:
            means = [
                np.mean(
                    [
                        d["raw"][s][str(mode)]["mean"]
                        for d in rr
                        if d["spec"]["family"] == f
                    ]
                )
                for f in sorted(set(x["spec"]["family"] for x in rr))
            ]
            summary[s][mode] = float(np.mean(means))
            print(s, mode, round(float(np.mean(means)), 4), np.round(means, 3).tolist())
    (ROOT / "logs" / f"{args.name}.json").write_text(
        json.dumps(
            dict(
                config=vars(args),
                summary=summary,
                results=rr,
                seconds=time.perf_counter() - start,
            )
        )
    )
