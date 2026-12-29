"""Replay generated starts for the route scheduler and the incumbent from step 23."""

from pathlib import Path
import os, sys, time, json
from concurrent.futures import ProcessPoolExecutor

for name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[name] = "1"
D = Path(__file__).resolve().parent
R = D.parent / "v19" if (D.parent / "v19").exists() else D.parent.parent / "lab4-v19"
S = R / "src"
sys.path.insert(0, str(S))
import submission

assert Path(submission.__file__).resolve().parent == S
from arena.maps import generate
from core import kitchen
from dynamics import initial, encode, decode, step
from transfer8 import realized

sys.path.insert(0, str(D.parent / "src"))
from route20 import Team

submission.Team = Team


def one(case):
    family, seed, origin = case
    spec = generate(family, seed)
    starts = list(range(origin, origin + 16))
    obs = [initial(spec, s) for s in starts]
    for o in (obs[1::2] if origin != 273129 else []):
        o["players"].reverse()
    k = kitchen(obs[0])
    agents = [submission.Agent(S) for _ in range(2)]
    for role, a in enumerate(agents):
        a.reset(starts, role)
    state = [encode(k, o) for o in obs]
    score = [0] * 16
    timings = []
    for t in range(400):
        if t == 23:
            assert all(
                e.active and e.plan is None and e.expected == z
                for e, z in zip(agents[0].sessions, state)
            )
            old = [
                score[j] + realized(k, state[j], e.team.actions[t:], 400 - t, e.option)
                for j, e in enumerate(agents[0].sessions)
            ]
        start = time.perf_counter()
        left = agents[0].act_batch(obs)
        timings.append(time.perf_counter() - start)
        right = agents[1].act_batch(obs)
        for i, (l, r) in enumerate(zip(left, right)):
            z, d = step(k, state[i], l, r)
            assert all(
                a.sessions[i].active and z == a.sessions[i].expected for a in agents
            )
            score[i] += d
            state[i] = z
            obs[i] = decode(k, z, t + 1)
    assert all(x >= y for x, y in zip(score, old))
    row = dict(
        family=family,
        seed=seed,
        starts=starts,
        reverse_odd=origin != 273129,
        v19=old,
        v20=score,
        gain=sum(score) - sum(old),
        step23_seconds=timings[23],
        max_seconds=max(timings),
    )
    print(
        family,
        seed,
        row["gain"],
        round(timings[23], 4),
        round(max(timings), 4),
        flush=True,
    )
    return row


if __name__ == "__main__":
    suite = sys.argv[1] if len(sys.argv) > 1 else "hold"
    if suite == "dev":
        seeds = range(1885391, 1885403)
        output = "paired20-dev.json"
        origin = 273129
    elif suite == "rooms":
        seeds = range(9721261, 9721273)
        output = "paired20-rooms.json"
        origin = 813401
    else:
        assert suite == "hold"
        seeds = (9721251, 9721252, 9721253)
        output = "paired20.json"
        origin = 713401
    families = (
        ("multiroom",)
        if suite == "rooms"
        else ("ring", "multiroom", "bottleneck", "open")
    )
    cases = [(f, s, origin) for s in seeds for f in families]
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(one, cases))
    (D / output).write_text(json.dumps(rows, indent=1), encoding="utf8")
    print(sum(r["gain"] for r in rows))
