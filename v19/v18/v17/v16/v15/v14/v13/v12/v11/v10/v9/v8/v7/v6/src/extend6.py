"""Compare the enlarged balanced-model graph to V5 and the two style-specific variants."""

from train_gate6 import (
    R,
    B,
    M,
    Agent,
    load_values,
    kitchen,
    initial,
    encode,
    decode,
    step,
    Partner,
    greedy,
)
from train_gate6 import (
    write_json,
    mean,
    np,
    ProcessPoolExecutor,
    time,
    argparse,
    json,
    lru_cache,
)


@lru_cache(None)
def enlarged():
    agent = Agent(B / "src")
    agent.table = load_values(R / "build/full6.npz")
    return agent


def sample(job):
    cell, offset = job
    idx = cell["index"]
    style = cell["style"]
    n = cell["n"]
    agent = enlarged()
    rows = []
    for i in range(n):
        seed = offset + idx * 1000 + i
        role = i % 2
        o = initial(M[idx], seed)
        if i // 2 % 2:
            o["players"].reverse()
        k = kitchen(o)
        z = encode(k, o)
        agent.reset([seed + 100], role)
        rng = np.random.default_rng(seed + 200)
        if style == "rush":
            mate = Partner(style)
            mate.reset([seed + 200], 1 - role)
        score = 0
        for t in range(400):
            a = agent.act_batch([o])[0]
            b = (
                mate.act_batch([o])[0]
                if style == "rush"
                else greedy(o, 1 - role, rng, style)
            )
            z, r = step(k, z, *((b, a) if role else (a, b)))
            o = decode(k, z, t + 1)
            score += r
        ref = cell["rows"][i]
        assert (ref["mode"], ref["seed"], ref["role"]) == (0, seed, role)
        rows.append(dict(seed=seed, role=role, orders=score, old=ref["orders"]))
    delta = mean(r["orders"] - r["old"] for r in rows)
    print(idx, style, round(delta, 4), flush=True)
    return dict(index=idx, style=style, rows=rows, delta=delta)


def choose(ordered):
    table = dict(np.load(B / "src/values.npz"))
    gate = dict(np.load(B / "src/gate.npz"))
    full = np.load(R / "build/full6.npz")
    enabled = gate["enabled"].copy()
    gains = []
    trained = []
    for i in range(len(M)):
        d = {u["style"]: u["delta"] for u in ordered if u["index"] == i}
        delta = mean(d.values())
        gains.append(delta)
        if delta > 0.10 and min(d.values()) >= -0.25:
            for k in ("q", "key", "board", "a"):
                table[k + str(i)] = full[k + str(i)]
            enabled[i] = True
            trained.append(i)
    gate.update(
        enabled=enabled, delta6=np.array(gains), selected6=np.array(trained, dtype="i1")
    )
    print("selected", trained, "mean gains", gains)
    np.savez_compressed(R / "build/values6.npz", **table)
    np.savez_compressed(R / "build/gate6.npz", **gate)
    return trained


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--rebuild", action="store_true")
    a = p.parse_args()
    log = R / "logs/extend6.json"
    if a.rebuild:
        choose(json.loads(log.read_bytes())["results"])
    else:
        base = json.loads((R / "logs/training-gate6.json").read_bytes())
        start = time.perf_counter()
        with ProcessPoolExecutor(a.workers) as pool:
            data = list(
                pool.map(
                    sample, [(c, base["config"]["offset"]) for c in base["results"]]
                )
            )
        selected = choose(data)
        write_json(
            log,
            dict(
                seconds=time.perf_counter() - start,
                workers=a.workers,
                results=data,
                selected=selected,
            ),
        )
