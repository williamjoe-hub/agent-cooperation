"""Plan handoffs on two independent event clocks. Replay all primitive actions."""

import time
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from offline import MAPS, ROOT
from dynamics import step, encode, initial
from core import kitchen

EXE = ROOT / "build" / ("handoff.exe" if os.name == "nt" else "handoff")


def search(k, z, width, n, delay, seed, cost, chance, noise, lag):
    offices = (*k.goals, *k.pots, *k.onions, *k.plates, *k.bridge)
    D = {(i, j): k.link[i, j] for i in offices for j in offices}
    D.update({(0, j): k.dist[j][z[0]] for j in (*k.onions, *k.plates)})
    D.update({(0, j): k.dist[j][z[1]] for j in k.bridge})
    a = [
        width,
        n,
        delay,
        seed,
        cost,
        chance,
        noise,
        lag,
        len(k.bridge),
        k.goals[0],
        *k.pots,
        k.onions[0],
        k.plates[0],
        *k.bridge,
        len(D),
    ]
    for (i, j), cost in D.items():
        a.extend([i, j, cost])
    data = subprocess.check_output([str(EXE)], input=" ".join(map(str, a)).encode())
    return [list(map(int, line.split())) for line in data.splitlines()]


def verify(k, start, plan, delay):
    seq = [[], []]
    pos = list(start[:2])
    ready = [-3, -3]
    slots = {}
    waits = {}

    def interact(role, goal, earliest=0):
        while True:
            a = k.first[goal][pos[role]]
            if a == 5:
                seq[role].extend([4] * max(0, earliest - len(seq[role]) - 1))
                seq[role].append(5)
                return len(seq[role])
            seq[role].append(a)
            pos[role] = k.moves[pos[role]][a]

    for e in plan:
        kind, y = divmod(e, 10)
        c = k.bridge[y]
        if kind < 2:
            interact(0, (k.onions[0], k.plates[0])[kind])
            slots[c] = interact(0, c, waits.get(c, 0) + 1)
        else:
            pot = kind - 2
            waits[c] = interact(1, c, slots.pop(c) + delay)
            t = interact(1, k.pots[pot], ready[pot])
            if ready[pot] >= 0:
                interact(1, k.goals[0])
                ready[pot] = -3
            else:
                ready[pot] += 1
                if not ready[pot]:
                    ready[pot] = t + 20
    z = start
    seq[0].extend([4] * (len(seq[1]) - len(seq[0])))
    deliveries = []
    commands = ""
    for t, (a, b) in enumerate(zip(*seq)):
        z, reward = step(k, z, a, b)
        if reward:
            deliveries.append(t)
        commands += str(a) + str(b)
    return deliveries, commands


def one(job):
    width, n, delay, seed, *opts = job
    o = initial(MAPS[8], seed)
    k = kitchen(o)
    z = encode(k, o)
    results = search(k, z, *job)
    if not results:
        return None
    orders, t, *plan = results[-1]
    deliveries, cmds = verify(k, z, plan, delay)
    assert len(deliveries) == orders and deliveries[-1] + 1 == t, (
        orders,
        t,
        deliveries,
    )
    return dict(
        idx=8,
        seed=seed,
        width=width,
        params=job,
        orders=orders,
        start=list(z[:2]),
        delivers=deliveries,
        path=cmds,
    )


if __name__ == "__main__":
    t = time.perf_counter()
    EXE.parent.mkdir(exist_ok=True)
    subprocess.run(
        ["g++", "-std=c++17", "-O3", str(ROOT / "src" / "handoff.cpp"), "-o", str(EXE)],
        check=True,
    )
    jobs = [
        (21000, 11, 1, seed, cost, 0.2, noise, lag)
        for seed in (1, 97, 138, 154, 177)
        for cost, noise, lag in (
            (6.333111799057356, 0.10991342857235287, 0.18739372927316372),
            (5.5, 0.3, 0.32),
            (4, 0.65, 0.12),
        )
    ]
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(one, jobs):
            if row is not None:
                print(
                    row["seed"],
                    row["orders"],
                    row["delivers"],
                    round(time.perf_counter() - t, 2),
                    flush=True,
                )
                if row["delivers"][-1] < 400:
                    rows.append(row)
    (ROOT / "logs" / "handoff.json").write_text(
        json.dumps(dict(rows=rows, seconds=time.perf_counter() - t))
    )
