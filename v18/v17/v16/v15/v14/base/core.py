"""Frozen episodic option values and a deterministic two-cook controller."""

from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np

# Plate readiness threshold (negative means wait until ready), bias towards
# short supply circuits, and preference for finishing a partly filled pot.
PROFILES = (
    (20, 0.0, 0.0),
    (-1, 0.0, 1.0),
    (3, 0.6, 4.0),
    (9, 1.6, 7.0),
    (20, 0.5, 1.0),
    (0, 0.0, 8.0),
)
INF = 1000


class Kitchen:
    def __init__(self, grid):
        w = self.w = len(grid[0])
        cells = sum(grid, ())
        self.floor = floor = {i for i, v in enumerate(cells) if v == 1}
        delta = (-w, w, 1, -1)
        # Pose index = 4*cell + orientation. A turn towards a wall costs a step.
        self.moves = moves = {}
        rev = {}
        faces = {}
        for p in sorted(floor):
            for d, offset in enumerate(delta):
                if p + offset not in floor:
                    faces.setdefault(p + offset, []).append(4 * p + d)
            for d in range(4):
                s = 4 * p + d
                moves[s] = [
                    4 * (p + k if p + k in floor else p) + a for a, k in enumerate(delta)
                ] + [s, s]
                for a, t in enumerate(moves[s][:4]):
                    rev.setdefault(t, []).append((s, a))
        self.dist, self.first = {}, {}
        for obj, starts in faces.items():
            dist = self.dist[obj] = dict.fromkeys(starts, 1)
            first = self.first[obj] = dict.fromkeys(starts, 5)
            q = deque(starts)
            while q:
                t = q.popleft()
                for s, a in rev.get(t, ()):
                    if s not in dist:
                        dist[s] = dist[t] + 1
                        first[s] = a
                        q.append(s)
        self.sites = {k: tuple(sorted(p for p in faces if cells[p] == k)) for k in (2, 4, 6, 7, 8)}
        self.ring = all(sum(p + k in floor for k in delta) == 2 for p in floor)
        self.onions, self.plates, self.goals, self.pots = [self.sites[k] for k in (4, 6, 7, 8)]
        self.counters = self.sites[2]
        self.xy = {p: divmod(p, w) for p in faces}
        self.link = link = {
            (i, j): min(self.dist[j].get(s, INF) for s in ss)
            for i, ss in faces.items()
            for j in faces
        }
        self.pot_cost = {
            p: min(link[o, p] for o in self.onions) + 0.3 * min(link[p, g] for g in self.goals)
            for p in self.pots
        }
        self.feed = {s for s in moves if not any(s in self.dist[p] for p in self.pots)}
        self.bridge = tuple(
            p
            for p in self.counters
            if any(s in self.feed for s in faces[p]) and any(s not in self.feed for s in faces[p])
        )
        self.relay = {b: min(link[b, p] for p in self.pots) for b in self.bridge}
        if self.bridge:
            self.pot_cost = {
                p: min(link[o, b] + link[b, p] for o in self.onions for b in self.bridge)
                + 0.3 * min(link[p, g] for g in self.goals)
                for p in self.pots
            }
        self.vector = (
            float(bool(self.feed)) * 3,
            len(self.pots),
            len(floor) / 25,
            sum(sum(t // 4 != s // 4 for t in moves[s][:4]) for s in moves) / len(moves),
            min(self.pot_cost.values()) / 6,
            max(self.pot_cost.values()) / 8,
            min(link[p, g] for p in self.pots for g in self.goals) / 6,
            min(16, min(link[b, p] for b in self.plates for p in self.pots)) / 7,
            len(self.bridge) / 5,
        )

    @lru_cache(maxsize=8192)
    def detour(self, start, block, goal):
        # Shortest route avoiding the other cook's current cell.
        q = deque([(start, -1)])
        visited = {start}
        while q:
            s, first = q.popleft()
            if self.dist[goal][s] == 1:
                return first
            for a, t in enumerate(self.moves[s][:4]):
                if t // 4 != block and t not in visited:
                    visited.add(t)
                    q.append((t, a if first < 0 else first))
        return -1


@lru_cache(maxsize=64)
def _geometry(grid):
    return Kitchen(grid)


def kitchen(obs):
    return _geometry(
        tuple(tuple(2 if v in (3, 5, 9) else v for v in row) for row in obs["objects"])
    )


def features(obs):
    return kitchen(obs).vector


def choose(vector, model):
    # Kernel Monte Carlo value regression. Identical contexts interpolate
    # their own sample mean; inverse-square distance smooths unseen layouts.
    d2 = np.square(model["features"] - vector).sum(axis=1)
    weights = 1.0 / (1e-7 + d2) ** 2
    return int(np.argmax(weights @ model["q"]))


class Controller:
    def __init__(self, option, use_a, use_b, seed):
        self.profile = PROFILES[option]
        self.avoid = use_a
        self.stock = use_b
        self.k = None
        self.seen = {}
        self.last_inv = None
        self.expected = None
        self.mismatch = False
        self.bypass = [None, None]

    def act(self, obs, role):
        return self.pair(obs)[role]

    def pair(self, obs):
        if self.k is None:
            self.k = kitchen(obs)
        k = self.k
        grid, times = obs["objects"], obs["pot_timers"]
        pos = [
            4 * (p["position"][1] * k.w + p["position"][0]) + p["direction"] for p in obs["players"]
        ]
        inv = [p["inventory"] for p in obs["players"]]
        if self.expected is not None and self.expected != pos:
            self.mismatch = True
        if self.last_inv != inv:
            self.seen.clear()
            self.last_inv = inv
        timers = {p: times[y][x] for p in k.pots for y, x in (k.xy[p],)}
        loose = {3: [], 5: [], 9: []}
        for c in k.counters:
            y, x = k.xy[c]
            if grid[y][x] != 2:
                loose[grid[y][x]].append(c)
        open_pots = [p for p, v in timers.items() if v > 20]
        cooking = [p for p, v in timers.items() if v <= 20]
        threshold, bias, progress = self.profile
        dist = k.dist
        link = k.link

        def nearest(s, sites):
            return min((p for p in sites if s in dist[p]), key=lambda p: dist[p][s], default=None)

        def drop(s):
            return nearest(s, [c for c in k.counters if grid[c // k.w][c % k.w] == 2])

        def feeder(i):
            s = pos[i]
            # Keep a free slot for the next missing resource.
            empty = [c for c in k.bridge if grid[c // k.w][c % k.w] == 2]
            if inv[i] != 1:
                if not empty:
                    return None
                return min(
                    empty, key=lambda b: dist[b][s] + (k.relay[b] * 0.95 if self.stock else 0)
                )
            plates = len(loose[5]) + (inv[1 - i] == 5)
            count = len(loose[3]) + (inv[1 - i] == 3)
            need = sum(timers[p] - 20 for p in open_pots)
            soon = self.stock and any(v == 21 for v in timers.values()) and count >= 1
            if not empty:
                return None
            if (cooking or soon) and not plates and (len(empty) > 1 or cooking):
                return nearest(s, k.plates)
            if count < min(need + int(self.stock), 3 if self.stock else 2):
                if len(empty) > 1 or plates or not cooking:
                    return nearest(s, k.onions)
            return None

        supply = [k.onions + tuple(loose[3]), k.plates + tuple(loose[5])]
        # Assign the urgent plate run to the cook who can reach the pot first.
        can_plate = []
        earliest = min((timers[p] for p in cooking), default=INF)
        for i, s in enumerate(pos):
            if inv[i] != 1 or s in k.feed or not cooking:
                continue
            routes = [
                (dist[b][s] + link[b, p], b)
                for b in supply[1]
                if s in dist[b]
                for p in cooking
                if timers[p] == earliest and link[b, p] < INF
            ]
            if routes:
                eta, b = min(routes)
                if (
                    earliest == 0
                    or (threshold >= 0 and earliest <= eta + threshold)
                    or not open_pots
                    or obs["remaining"] < 35
                ):
                    can_plate.append((eta, i, b))
        plate_agent = {}
        if can_plate and inv.count(5) < len(cooking):
            _, i, b = min(can_plate)
            plate_agent[i] = b
            if len(cooking) > 1 and max(timers.values()) <= 7 and 5 not in inv:
                plate_agent.update({i: b for _, i, b in can_plate})

        def target(i):
            s, other = pos[i], pos[1 - i]
            if s in k.feed:
                return feeder(i)
            if inv[i] == 9:
                return nearest(s, k.goals)
            if inv[i] == 5:
                if cooking:
                    return min(
                        cooking, key=lambda p: max(timers[p] + 1, dist[p][s]) + 0.1 * timers[p]
                    )
                return drop(s)
            if inv[i] == 3:
                if open_pots:
                    return min(
                        open_pots,
                        key=lambda p: dist[p][s]
                        + progress * (timers[p] - 21)
                        + bias * k.pot_cost[p],
                    )
                if (
                    5 not in inv
                    and not plate_agent
                    and (not self.stock or inv[1 - i] != 1 or k.bridge)
                ):
                    return drop(s)
                if not self.stock:
                    return drop(s)
                return min(cooking, key=lambda p: timers[p] + 0.5 * dist[p][s])
            soup = nearest(s, loose[9])
            if soup is not None:
                return soup
            if i in plate_agent:
                return plate_agent[i]
            if open_pots or (self.stock and not k.bridge and (5 in inv or plate_agent)):
                sources = [o for o in supply[0] if s in dist[o]]
                if sources:
                    return min(
                        sources,
                        key=lambda o: dist[o][s]
                        + 0.45 * min(link[o, p] for p in (open_pots or cooking)),
                    )
                if k.bridge and inv[1 - i] in (3, 5):
                    empty = [b for b in k.bridge if grid[b // k.w][b % k.w] == 2]
                    if empty:
                        return min(
                            empty,
                            key=lambda b: dist[b][other] + (k.relay[b] * 0.95 if self.stock else 0),
                        )
            return None

        goals = [target(0), target(1)]
        a = [k.first[g][s] if g is not None else 4 for g, s in zip(goals, pos)]
        # Wait next to a busy pot without occupying the service square.
        waiting = [inv[i] == 3 and not open_pots and goals[i] in cooking for i in (0, 1)]
        for i in (0, 1):
            if waiting[i] and dist[goals[i]][pos[i]] <= 3:
                a[i] = 4
            if inv[i] == 5 and a[i] == 5 and goals[i] in cooking and timers[goals[i]] > 0:
                a[i] = 4

        state = (*pos, *inv, *timers.values(), *(tuple(v) for v in loose.values()))
        repeat = self.seen.get(state, 0)
        self.seen[state] = repeat + 1
        if self.avoid and not k.bridge:
            # Resolve a contested tile before either player commits the move.
            x, y = pos[0] // 4, pos[1] // 4
            nx, ny = [k.moves[s][m] // 4 for s, m in zip(pos, a)]
            if nx == ny or (nx == y and ny == x):
                if nx == x or ny == y:
                    j = 0 if nx == x else 1
                    i = 1 - j
                    alt = k.detour(pos[i], pos[j] // 4, goals[i])
                    if alt >= 0:
                        a[i] = alt
                    elif a[j] == 4 and (waiting[j] or goals[j] is None):
                        self._yield(pos, a, j)
                    else:
                        a[i] = 4
                elif nx == ny:
                    priority = [
                        ((9, 5, 3, 1).index(inv[i]) + 5 * waiting[i], dist[goals[i]][pos[i]], i)
                        for i in (0, 1)
                    ]
                    a[max(priority)[2]] = 4
                else:
                    options = []
                    for i in (0, 1):
                        alt = k.detour(pos[i], pos[1 - i] // 4, goals[i])
                        if alt >= 0:
                            options.append((inv[i] == 9, waiting[1 - i], i, alt))
                    if options:
                        _, _, i, alt = min(options)
                        a[i] = alt
                    else:
                        j = 1 if inv[0] in (9, 5) else 0
                        self._yield(pos, a, j)
        if self.avoid and k.ring and self.mismatch:
            # A partner who does not follow the joint plan may block a whole
            # one-cell corridor. Commit to the other arc after a conflict.
            for i in (0, 1):
                g, s, other = goals[i], pos[i], pos[1 - i]
                if g is None or a[i] == 5:
                    self.bypass[i] = None
                    continue
                if self.bypass[i] and self.bypass[i][0] != g:
                    self.bypass[i] = None
                if self.bypass[i] is None and (repeat or k.moves[s][a[i]] // 4 == other // 4):
                    self.bypass[i] = (g, other // 4)
                if self.bypass[i]:
                    alt = k.detour(s, self.bypass[i][1], g)
                    if alt >= 0 and k.moves[s][alt] // 4 != other // 4:
                        a[i] = alt
                    else:
                        self.bypass[i] = None
        if repeat and (not cooking or earliest == 0 or repeat >= 2) and not k.bridge:
            # Break deterministic cycles, including unexpected partner behaviour.
            for i in (0, 1):
                if a[i] != 5 and (repeat + i) % 4 != 0:
                    candidates = [
                        m
                        for m, t in enumerate(k.moves[pos[i]][:4])
                        if t // 4 not in (pos[0] // 4, pos[1] // 4)
                    ]
                    if candidates:
                        a[i] = candidates[
                            (obs["step"] // 3 + i * 7 + repeat // 2) % len(candidates)
                        ]
        self.expected = [k.moves[s][m] for s, m in zip(pos, a)]
        return a

    def _yield(self, pos, a, j):
        choices = [
            (m, t)
            for m, t in enumerate(self.k.moves[pos[j]][:4])
            if t // 4 not in (pos[0] // 4, pos[1] // 4)
        ]
        if choices:
            a[j] = max(
                choices, key=lambda z: sum(t // 4 != z[1] // 4 for t in self.k.moves[z[1]][:4])
            )[0]
        else:
            a[1 - j] = 4


class Agent:
    def __init__(self, artifact_dir):
        with np.load(Path(artifact_dir) / "model.npz", allow_pickle=False) as weights:
            self.model = dict(weights)
        self.flags = self.model["flags"].tolist()

    def reset(self, episode_seeds, role):
        self.role = role
        self.seeds = list(episode_seeds)
        self.controllers = [None] * len(self.seeds)

    def act_batch(self, observations):
        actions = []
        for i, ob in enumerate(observations):
            if self.controllers[i] is None:
                option = choose(features(ob), self.model)
                self.controllers[i] = Controller(option, *self.flags, self.seeds[i])
            actions.append(int(self.controllers[i].act(ob, self.role)))
        return actions
