"""Receding-horizon best response to a cooperative partner.

Intent prediction reproduces the distance preferences and tie order from the
course's policy_lib.greedy without drawing private noise. Style is inferred
only from observed transitions. Search scores use a separate heuristic estimate
of unfinished work. Only actual deliveries enter training and evaluation.
"""

from collections import deque
from functools import lru_cache

from core import Controller, kitchen
from dynamics import advance17, decode, encode, step


@lru_cache(maxsize=16384)
def routes(k, pose):
    """Static greedy distance, turn preference and first action for a facing."""
    cell = pose // 4
    costs = {cell: (0, 4)}
    queue = [cell]
    directions = (-k.w, k.w, 1, -1)
    for c in queue:
        d, action = costs[c]
        for a, offset in enumerate(directions):
            p = c + offset
            if p in k.floor and p not in costs:
                costs[p] = (d + 1, action if d else a)
                queue.append(p)
    out = {}
    for obj in k.first:
        for a, offset in enumerate(directions):
            p = obj - offset
            if p in costs:
                d, action = costs[p]
                if not d:
                    action = 5 if pose % 4 == a else a
                entry = (d * 10 + (a != pose % 4), action)
                if obj not in out or entry[0] < out[obj][0]:
                    out[obj] = entry
    return out


@lru_cache(maxsize=65536)
def intend(k, pose, inv, other, timers, items, style):
    costs = routes(k, pose)
    need = max(timers) > 20
    cooking = min(timers) <= 20
    relay = pose in k.feed
    options = []

    def add(obj, bonus=0):
        if obj in costs:
            dist, action = costs[obj]
            options.append((dist + bonus, obj, action))

    if inv == 9:
        for goal in k.goals:
            add(goal)
    elif inv in (3, 5):
        for p, t in zip(k.pots, timers):
            if inv == 3 and t > 20:
                add(p)
            if inv == 5 and t <= 20:
                add(p, t * (1 if style == 2 else 2))
        if relay or not (need if inv == 3 else cooking):
            occupied = dict(items)
            for p in k.bridge if relay else k.counters:
                if p not in occupied:
                    add(p)
    else:
        plate = cooking and other != 5
        for c, h in items:
            if h == 9:
                add(c, -200 if style == 1 else -120)
            if not relay:
                if h == 5 and plate:
                    add(c, -80 if style == 1 else -40)
                if h == 3 and need:
                    add(c)
        if plate and (not relay or not any(h == 5 for c, h in items)):
            for c in k.plates:
                add(c, -70 if style == 1 else -30)
        if need and (not relay or sum(h == 3 for c, h in items) < 2):
            for c in k.onions:
                add(c, 10)
    return min(options)[2] if options else -1


def predict(k, state, i, style):
    a = intend(k, state[i], state[i + 2], state[3 - i], state[4], state[5], style)
    if a < 0:
        return 4
    if a < 4 and k.moves[state[i]][a] // 4 == state[1 - i] // 4:
        return 4
    return a


@lru_cache(maxsize=16384)
def retreat(k, s, block):
    seen = {s // 4, block}
    paths = [(s, None)]
    for u, first in paths:
        nxt = []
        for a, t in enumerate(k.moves[u][:4]):
            if t // 4 not in seen:
                seen.add(t // 4)
                nxt.append((t, a if first is None else first))
        if len(nxt) > 1:
            return nxt[0][1]
        paths.extend(nxt)
    return 4


VALUES = [0.54 + (20 - n) * 0.007 for n in range(21)] + [0.36, 0.18, 0]
HAND = {1: 0.0, 3: 0.08, 5: 0.052, 9: 0.84}


def potential(state):
    return point24(state[4], state[2], state[3], min(3, len(state[5])))


@lru_cache(24576)
def point24(timers, a, b, count):
    return sum(VALUES[t] for t in timers) + HAND[a] + HAND[b] + .02 * count


@lru_cache(maxsize=128)
def transfer(k):
    if k.bridge:
        return ()
    # Two cooks can use opposite faces of a counter to skip a long walk.
    gain = {}
    for b in k.counters:
        for p in k.pots:
            direct = min(k.link[o, p] for o in k.onions)
            via = min(k.link[o, b] for o in k.onions) + k.link[b, p]
            if via < direct - 1:
                gain[b] = max(gain.get(b, 0), direct - via)
    return tuple(sorted(gain, key=lambda b: -gain[b]))


@lru_cache(maxsize=256)
def staging(k):
    return {
        p: tuple(
            c
            for c in k.counters
            if k.link[c, p] <= 3
            and any(k.link[o, c] + k.link[c, p] <= k.link[o, p] + 2 for o in k.onions)
        )
        for p in k.pots
    }


@lru_cache(maxsize=1024)
def serving_paths(k, p):
    """Paths to each serving face and onward travel to the nearest goal."""
    rev = {}
    for pose, moves in k.moves.items():
        for a, t in enumerate(moves[:4]):
            rev.setdefault(t, []).append((pose, a))
    paths = []
    for face, first in k.first[p].items():
        if first != 5:
            continue
        dist = {face: 1}
        policy = {face: 5}
        queue = [face]
        for u in queue:
            for s, a in rev.get(u, ()):
                if s not in dist:
                    dist[s] = dist[u] + 1
                    policy[s] = a
                    queue.append(s)
        paths.append((dist, policy, min(k.dist[g].get(face, 1000) for g in k.goals)))
    return paths


@lru_cache(maxsize=32768)
def serve(k, p, s, t):
    paths = serving_paths(k, p)
    if len(paths) < 2:
        return k.first[p]
    return min(
        (route for route in paths if s in route[0]),
        key=lambda route: max(route[0][s], t + 1) + route[2],
    )[1]


OPTIONS = (
    # horizon, beam, time cost, progress preference, terminal progress, staging
    (70, 11, 0.032, 0.002, 0.80, True),
    (91, 22, 0.033, 0.002, 0.82, True),
    (77, 21, 0.030, 0.005, 0.84, False),
    (102, 14, 0.025, 0.003, 0.76, False),
    (97, 16, 0.036, 0.005, 0.78, True),
    (72, 14, 0.022, 0.004, 0.85, True),
)


class Cross:
    def __init__(self, option, role):
        self.role = role
        self.option = option
        (
            self.horizon,
            self.beam,
            self.cost,
            self.preference,
            self.terminal,
            self.stage,
        ) = OPTIONS[option]
        self.k = None
        self.style = 0
        self.scores = [0, 0, 0]
        self.prev = None
        self.plan = deque()
        self.fallback = Controller(option, True, True, 1)
        self.idle = 0
        self.steps = 0

    def act(self, obs):
        if self.k is None:
            self.k = kitchen(obs)
        return self.policy(encode(self.k, obs), obs["remaining"])

    def policy(self, state, remaining):
        k, i = self.k, self.role
        j = 1 - i
        if self.prev is not None:
            self.idle = self.idle + 1 if self.prev[2:4] == state[2:4] else 0
            # Compare predicted teammate transitions, accounting for blocked moves.
            for style in range(3):
                a = predict(k, self.prev, j, style)
                new, _ = step(
                    k, self.prev, *((self.last, a) if i == 0 else (a, self.last))
                )
                if (new[j], new[2 + j]) != (state[j], state[2 + j]):
                    self.scores[style] += 1
            self.style = min(range(3), key=self.scores.__getitem__)
        self.prev = state
        self.steps += 1
        if self.plan and self.plan[0][0] != state:
            self.plan.clear()
        # Back off when none of the three models describes this teammate.
        if (self.steps > 20 and min(self.scores) > 0.42 * self.steps) or self.idle > 22:
            self.plan.clear()
            self.last = self.fallback.act(decode(k, state, 400 - remaining), i)
            return self.last
        if not self.plan:
            self.plan.extend(
                cached_search(
                    k,
                    i,
                    self.style,
                    state,
                    min(self.horizon + 1, remaining),
                    self.horizon,
                    self.beam,
                    self.cost,
                    self.preference,
                    self.terminal,
                    self.stage,
                )
            )
        if not self.plan:
            a = self.fallback.act(decode(k, state, 400 - remaining), i)
        else:
            _, a = self.plan.popleft()
        self.last = a
        return a

    def goals(self, state):
        return self.options17(self.k, self.role, self.stage, state)

    @staticmethod
    @lru_cache(32768)
    def options17(k, i, stage, state):
        s, u, v, ts, items = state[i], state[i + 2], state[3 - i], state[4], state[5]
        dist = k.dist

        def closest(xs, n=1):
            return sorted((x for x in xs if s in dist[x]), key=lambda x: dist[x][s])[:n]

        if u == 9:
            return closest(k.goals)
        need = max(ts) > 20
        active = min(ts) <= 20
        if s in k.feed:
            if u != 1:
                return closest([b for b in k.bridge if b not in dict(items)], 5)
            choices = []
            # Once both pots are busy, prepare an extra plate or resume onion
            # supply if the partner already holds a plate or can collect one.
            stocked = any(h == 5 for c, h in items)
            if (need or stocked or v == 5) and sum(h == 3 for c, h in items) < 3:
                choices += closest(k.onions, 2)
            if (5 != v or not need) and not stocked:
                choices += closest(k.plates)
            return choices
        if u == 1:
            choices = closest([c for c, h in items if h == 9])
            if need or active:
                choices += closest(k.onions + tuple(c for c, h in items if h == 3), 2)
            if active or min(ts) == 21 or (k.bridge and 5 != v):
                choices += closest(k.plates + tuple(c for c, h in items if h == 5))
            # Also consider meeting a loaded partner at the likely handoff.
            if k.bridge and v in (3, 5):
                costs = routes(k, state[1 - i])
                available = [
                    b
                    for b in k.bridge
                    if b in costs and s in dist[b] and b not in dict(items)
                ]
                if available:
                    choices.append(min(available, key=lambda b: (costs[b][0], b)))
            if not choices and k.bridge:
                choices += closest(k.bridge, 2)
            if not choices:
                choices += closest(k.plates)
            return choices
        if u == 3:
            choices = [p for p, t in zip(k.pots, ts) if t > 20]
            if not choices:
                choices.extend(k.pots)
            if not need or not active and min(ts) == 21 and v == 3:
                choices += closest([c for c in k.counters if c not in dict(items)])
            if transfer(k) and sum(h == 3 for _, h in items) < 3:
                choices += closest([c for c in transfer(k) if c not in dict(items)], 2)
            elif stage and not k.bridge and len(items) < 2:
                candidates = [
                    c
                    for p, t in zip(k.pots, ts)
                    if t <= 20
                    for c in staging(k)[p]
                    if c not in dict(items)
                ]
                choices += closest(candidates)
        else:
            choices = [p for p, t in zip(k.pots, ts) if t <= 21]
            if not active:
                choices += closest([c for c in k.counters if c not in dict(items)])
        return choices

    @staticmethod
    def walk(k, i, style, stage, state, g, limit):
        # Horizon affects the stopping point only. Reuse a long path and
        # count deliveries strictly before the truncated endpoint.
        end, score, seq, hits = Cross.expansion(k, i, style, stage, state, g, max(22,limit))
        if len(seq) <= limit:
            return end, score, seq
        earned = sum(x < limit for x in hits) if hits else 0
        return seq[limit][0], earned, seq[:limit]

    @staticmethod
    @lru_cache(24576)
    def expansion(k, i, style, stage, state, g, limit):
        j = 1 - i
        path = []
        total = 0
        hits = []
        delay = 0
        blocked = None
        prev = None
        policy = k.first[g] if g is not None else None
        if stage and g in k.pots and state[2 + i] == 5:
            policy = serve(k, g, state[i], state[4][k.pots.index(g)])
        for t in range(limit):
            s = state[i]
            q = state[j]
            a = policy[s] if policy is not None else 4
            b = predict(k, state, j, style)
            next_q = k.moves[q][b] // 4
            if a < 4:
                if blocked is not None:
                    alt = k.detour(s, blocked, g)
                    if alt >= 0:
                        a = alt
                nxt = k.moves[s][a] // 4
                if nxt == next_q:
                    alt = k.detour(s, next_q, g)
                    if alt >= 0:
                        a = alt
                        blocked = next_q
                    elif nxt == q // 4:
                        a = retreat(k, s, nxt)
                    else:
                        a = 4
            path.append((state, a))
            if a != 5 and b != 5:
                ms, mq = k.moves[s][a], k.moves[q][b]
                if ms//4 == mq//4 or (ms//4 == q//4 and mq//4 == s//4):
                    ms, mq = (s & ~3) | (ms & 3), (q & ~3) | (mq & 3)
                p0,p1 = (mq,ms) if i else (ms,mq)
                new = (p0,p1,state[2],state[3],advance17(state[4]),state[5])
                r = 0
            else:
                new, r = step(k, state, b, a) if i else step(k, state, a, b)
            if r:
                total += r
                hits += [t] * r
            if new[2 + i] != state[2 + i]:
                state = new
                break
            if a == 5 or new[i] == s or new[i] == prev:
                delay += 1
                if delay >= 3 and (
                    g not in k.pots or state[2 + i] != 5 or min(state[4]) > 20
                ):
                    state = new
                    break
            prev = s
            state = new
        return state, total, path, hits

    def search(self, state, remaining):
        # Only the first twenty controls are consumed before the next replanning pass.
        horizon = min(self.horizon, remaining)
        k, i = self.k, self.role
        buckets = [{} for _ in range(horizon+1)]
        buckets[0][state] = (0,0,[],0.0,0)
        history_best = {}
        value = -9999
        result = ()
        terminal = self.terminal if remaining > horizon else .15
        width, style, stage = self.beam, self.style, self.stage
        pref, cost, walk = self.preference, self.cost, self.walk
        def order(x):
            return -x[1][0]
        for d, bucket in enumerate(buckets):
            if not bucket:
                continue
            for old, (_, orders, history, bonus, depth) in sorted(bucket.items(),key=order)[:width]:
                base = potential(old)
                limit = min(22,horizon-depth)
                for new, served, more in expand(walk, k, i, style, stage, old, limit):
                    length = depth + len(more)
                    count = orders + served
                    if length < horizon and history_best.get((new, count), 999) <= length:
                        continue
                    pot = potential(new)
                    extra = bonus + (horizon - length) * pref * (served + pot - base)
                    if length >= horizon:
                        score = count + pot * terminal + extra
                        if score > value:
                            value = score
                            result = history if depth >= 20 else history + more
                        continue
                    history_best[new,count] = length
                    target = buckets[max(d+1, length//6)]
                    score = count + pot + extra - cost*length
                    if new not in target or score > target[new][0]:
                        prefix = history if depth >= 20 else history + more
                        target[new] = (score,count,prefix,extra,length)
        return tuple(result[:20])


def cached_search(k,role,style,state,remaining,horizon,beam,cost,preference,terminal,stage):
    return final24(k,role,style,state,min(remaining,1+horizon),horizon,beam,cost,preference,terminal,stage)


@lru_cache(maxsize=4096)
def final24(
    k, role, style, state, remaining, horizon, beam, cost, preference, terminal, stage
):
    """Pure search. Cached responses depend only on geometry, observation and settings."""
    planner = Cross(0, role)
    planner.k = k
    planner.style = style
    planner.horizon, planner.beam, planner.cost = horizon, beam, cost
    planner.preference, planner.terminal, planner.stage = preference, terminal, stage
    return planner.search(state, remaining)

@lru_cache(12288)
def expand(walk,k,i,style,stage,old,limit):
    return tuple(walk(k,i,style,stage,old,g,limit) for g in (Cross.options17(k,i,stage,old) or (None,)))
