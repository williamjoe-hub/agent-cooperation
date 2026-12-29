"""Single-condition act_batch timing. Uses the unmodified Agent batch loop."""

import os, sys, time, json
from bench import *


def sample(j, role, n, partner, var):
    install(var)
    name = RULES[j % 3] if partner == "rule" else partner
    ally = peer(name)
    ss = [9035707 + 299932 * j + 1999 * v for v in range(n)]
    m = layout(j)
    obs = [initial(m, s) for s in ss]
    for o in obs[1::2]:
        o["players"].reverse()
    ally.reset([s + 2 - role for s in ss], 1 - role)
    wall = time.perf_counter()
    cpu = time.process_time()
    model = agent()
    model.reset([s + 1 + role for s in ss], role)
    init = time.perf_counter() - wall, time.process_time() - cpu
    print("init", init, mem(), flush=True)
    profile = []
    scores = [0] * n
    for t in range(400):
        wall = time.perf_counter()
        cpu = time.process_time()
        acts = model.act_batch(obs)
        dur = time.perf_counter() - wall, time.process_time() - cpu
        if not t:
            k = model.sessions[0].k
            zs = [encode(k, o) for o in obs]
        busy = sum(e.active for e in model.sessions)
        profile.append((*dur, busy))
        if t % 40 == 0 or dur[0] > 2:
            memory = mem()
            print(
                t,
                busy,
                *(round(x, 3) for x in dur),
                [round(x, 3) for x in np.asarray(profile)[:, :2].sum(0)],
                memory,
                flush=True,
            )
            if memory[-1] > 423:
                raise MemoryError(memory)
            if free_virtual() < 1100:
                raise MemoryError("low system commit")
        bcts = ally.act_batch(obs)
        for v, (a, b) in enumerate(zip(acts, bcts)):
            assert type(a) is int and 0 <= a < 6
            zs[v], r = step(k, zs[v], *((b, a) if role else (a, b)))
            scores[v] += r
            obs[v] = decode(k, zs[v], t + 1)
    p = np.asarray(profile)
    team = p[:, 2] > 0
    stats = dict(
        j=j,
        role=role,
        n=n,
        partner=name,
        variant=var,
        scores=scores,
        init=init,
        full=bool(os.getenv("FULL")),
        memory_MiB=mem(),
        totals=p[:, :2].sum(0).tolist(),
        peaks=p[:, :2].max(0).tolist(),
        post=p[~team, :2].sum(0).tolist(),
        post_peaks=p[~team, :2].max(0).tolist(),
        peak_ticks=p[:, :2].argmax(0).tolist(),
        interventions=[getattr(e, "used24", 0) for e in model.sessions],
    )
    print(json.dumps(stats), flush=True)
    (D / f"profile-{var}-{j}-{role}-{n}.json").write_text(
        json.dumps(dict(summary=stats, frames=profile)), encoding="utf8"
    )


if __name__ == "__main__":
    sample(*map(int, sys.argv[1:4]), *sys.argv[4:])
