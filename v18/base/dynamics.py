"""Compact deterministic transition model for planning (visible state only)."""

import random
from functools import lru_cache

@lru_cache(1024)
def advance17(timers):
    return tuple(p - 1 if 0 < p <= 20 else p for p in timers)



def encode(k, obs):
    p, q = obs["players"]
    w = k.w
    x, y = p["position"]
    u, v = q["position"]
    obj, timers = obs["objects"], obs["pot_timers"]
    return (
        (y * w + x) * 4 + p["direction"],
        (v * w + u) * 4 + q["direction"],
        p["inventory"],
        q["inventory"],
        tuple(timers[c // w][c % w] for c in k.pots),
        tuple((c, obj[c // w][c % w]) for c in k.counters if obj[c // w][c % w] != 2),
    )


def step(k, state, a0, a1):
    s, t, u, v, pots, items = state
    x, y = k.moves[s][a0], k.moves[t][a1]
    if x // 4 == y // 4 or (x // 4 == t // 4 and y // 4 == s // 4):
        x, y = s // 4 * 4 + x % 4, t // 4 * 4 + y % 4
    n = 0
    if a0 == 5 or a1 == 5:
        for i in (0, 1):
            if i == 0:
                if a0 != 5:
                    continue
                z, h = s, u
            else:
                if a1 != 5:
                    continue
                z, h = t, v
            c = z // 4 + (-k.w, k.w, 1, -1)[z % 4]
            if c in k.pots:
                j = k.pots.index(c)
                value = pots[j]
                if h == 3 and value > 20:
                    pots = pots[:j] + (value - 1,) + pots[j + 1 :]
                    h = 1
                elif h == 5 and value == 0:
                    pots = pots[:j] + (23,) + pots[j + 1 :]
                    h = 9
            elif c in k.goals:
                if h == 9:
                    h = 1
                    n += 1
            elif c in k.onions:
                if h == 1:
                    h = 3
            elif c in k.plates:
                if h == 1:
                    h = 5
            elif c in k.counters:
                d = dict(items)
                if h == 1:
                    h = d.pop(c, 1)
                elif c not in d:
                    d[c], h = h, 1
                items = tuple(sorted(d.items()))
            if i == 0:
                u = h
            else:
                v = h
    pots = advance17(pots)
    return (x, y, u, v, pots, items), n


def decode(k, state, t):
    s0, s1, h0, h1, pots, items = state
    w = k.w
    height = max(k.floor) // w + 2
    walls = [[int(y * w + x not in k.floor) for x in range(w)] for y in range(height)]
    grid = [[c + 1 for c in row] for row in walls]
    timers = [[0] * w for _ in grid]
    for obj, sites in k.sites.items():
        for c in sites:
            grid[c // w][c % w] = obj
    for c, value in items:
        grid[c // w][c % w] = value
    for c, value in zip(k.pots, pots):
        timers[c // w][c % w] = value
    players = [
        dict(position=[s // 4 % w, s // 4 // w], direction=s % 4, inventory=h)
        for s, h in ((s0, h0), (s1, h1))
    ]
    return dict(
        width=w,
        height=height,
        walls=walls,
        objects=grid,
        pot_timers=timers,
        step=t,
        remaining=400 - t,
        players=players,
    )


def initial(spec, seed):
    rng = random.Random(seed)
    board = spec["grid"]
    w = len(board[0])
    terrain = {"W": 2, "O": 4, "B": 6, "X": 7, "P": 8, " ": 1}
    grid = [[terrain[c] for c in row] for row in board]
    players = []
    for origin in spec["starts"]:
        start = tuple(origin)
        if spec["source"] == "generated":
            paths = [start]
            for x, y in paths:
                for p in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                    if grid[p[1]][p[0]] == 1 and p not in paths:
                        paths.append(p)
            start = rng.choice(
                [p for p in paths if not players or list(p) != players[0]["position"]]
            )
        players.append(
            dict(position=list(start), direction=rng.randrange(4), inventory=1)
        )
    return dict(
        width=w,
        height=len(board),
        step=0,
        remaining=400,
        objects=grid,
        walls=[[int(c != 1) for c in row] for row in grid],
        pot_timers=[[23 if c == 8 else 0 for c in row] for row in grid],
        players=players,
    )
