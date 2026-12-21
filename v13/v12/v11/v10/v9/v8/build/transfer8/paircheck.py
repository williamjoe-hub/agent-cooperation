"""Check the submitted episode interface on starts used by verify_transfer.py."""

from bench import *
import submission
import handoff8 as transfer8

assert Path(transfer8.__file__).resolve() == D / "handoff8.py"
assert Path(submission.__file__).resolve() == R / "base/submission.py"
# Test-only replacement mirrors the one-line change used to install the module.
submission.Team = transfer8.Team


def verify(row):
    f, seed = row["family"], row["seed"]
    spec = generate(f, seed)
    n = len(row["transfer8"]["orders"])
    seeds = [3141590 + seed * 100 + i for i in range(n)]
    obs = [initial(spec, s) for s in seeds]
    for i in range(1, n, 2):
        obs[i]["players"].reverse()
    k = kitchen(obs[0])
    pair = [submission.Agent(R / "base") for i in range(2)]
    for i, a in enumerate(pair):
        a.reset([s + 1001 + i for s in seeds], i)
    states = [encode(k, o) for o in obs]
    totals = np.zeros(n, int)
    timings = []
    for t in range(400):
        actions = []
        for a in pair:
            ts = time.perf_counter()
            actions.append(a.act_batch(obs))
            timings.append(time.perf_counter() - ts)
            assert all(x.active and x.plan is None for x in a.sessions)
        for j, (x, y) in enumerate(zip(*actions)):
            states[j], r = step(k, states[j], x, y)
            totals[j] += r
        obs = [decode(k, z, t + 1) for z in states]
    assert totals.tolist() == row["transfer8"]["orders"]
    return dict(
        family=f,
        seed=seed,
        orders=totals.tolist(),
        agreed=True,
        max_batch=max(timings),
        total=sum(timings),
    )


if __name__ == "__main__":
    rows = json.loads((D / "paired.json").read_bytes())
    rows = [r for r in rows if r["family"] != "handoff"]
    for r in json.loads((D / "holds.json").read_bytes()):
        r["transfer8"] = r["handoff8"]
        rows.append(r)
    chosen = []
    for f in FAMILIES:
        sel = [row for row in rows if row["family"] == f]
        chosen.append(
            max(
                sel,
                key=lambda row: sum(row["transfer8"]["orders"])
                - sum(row["exact"]["orders"]),
            )
        )
    results = []
    for row in chosen:
        result = verify(row)
        print(result, flush=True)
        results.append(result)
    (D / "paircheck.json").write_text(json.dumps(results))
