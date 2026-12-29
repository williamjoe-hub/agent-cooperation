"""Short-horizon responses to unknown teammates, including sustained inactivity."""

from functools import lru_cache
from core import Controller
from cross import Cross, retreat, serve
from dynamics import advance17, step, decode

# Prepare plates either early, near readiness, on completion, or never.
TRAITS = ((4, 3, 0), (3, 3, 0), (18, 1, 0), (0, 6, 1), (25, 0, 2), (-3, 3, 3))
STATIC = 6
WANDER = 7
COORDINATED = 8


def _view(k, z, turn):
    """Project a state onto the fields the joint controller reads after setup."""
    w = k.w
    height = max(k.floor) // w + 2
    grid = [[2] * w for _ in range(height)]
    timers = [[0] * w for _ in range(height)]
    for cell, held in z[5]:
        grid[cell // w][cell % w] = held
    for cell, timer in zip(k.pots, z[4]):
        timers[cell // w][cell % w] = timer
    players = [
        dict(
            position=(pose // 4 % w, pose // 4 // w),
            direction=pose % 4,
            inventory=z[n + 2],
        )
        for n, pose in enumerate(z[:2])
    ]
    return dict(
        objects=grid,
        pot_timers=timers,
        players=players,
        step=turn,
        remaining=400 - turn,
    )


@lru_cache(49152)
def intent(k, z, i, mode):
    """Approximate the next motion from role-specific workstation costs."""
    if mode >= COORDINATED:
        ctrl = Controller(mode - COORDINATED, True, True, 0)
        ctrl.k = k
        ctrl.mismatch = True
        return ctrl.act(_view(k, z, 0), i)
    if mode >= STATIC:
        return 4
    s, q = z[i], z[1-i]
    target = goal24(k, s, z[i+2], z[3-i] == 5, z[4], z[5], mode)
    if target is None:
        return 4
    a = k.first[target][s]
    if a < 4 and k.moves[s][a] // 4 == q // 4:
        b = k.detour(s, q // 4, target)
        return b if b >= 0 else 4
    return a


@lru_cache(49152)
def goal24(k, s, h, peer_plate, timers, items, mode):
    """The target depends only on the current cook, order state and plate commitment."""
    if not k.feed and not items and len(timers)==2:
        return direct24(k, s, h, peer_plate, timers[0], timers[1], mode)
    d = k.dist
    active = min(timers) <= 20
    need = max(timers) > 20
    margin, progress, pref = TRAITS[mode]
    choices = []

    def add(sites, cost):
        for c in sites:
            if s in d[c]:
                choices.append((cost + d[c][s], -c if mode == 1 else c, c))

    if h == 9:
        add(k.goals, 0)
    elif s in k.feed:
        if h != 1:
            for c in k.bridge:
                if c not in dict(items):
                    add((c,), 0.65 * k.relay[c])
        else:
            if active and not peer_plate and not any(item == 5 for c, item in items):
                add(k.plates, -16)
            if need:
                add(k.onions, 0)
    elif h == 3:
        for c, t in zip(k.pots, timers):
            if t > 20:
                add((c,), progress * (t - 21) + (k.pot_cost[c] * 0.6 if pref else 0))
    elif h == 5:
        for c, t in zip(k.pots, timers):
            if t <= 20:
                add((c,), 0.4 * t)
    else:
        add(tuple(c for c, item in items if item == 9), -32)
        if need:
            add(k.onions, 2)
            add(tuple(c for c, item in items if item == 3), 0)
        if active and not peer_plate and pref != 2:
            for c in k.plates + tuple(c for c, item in items if item == 5):
                if s in d[c] and (
                    not need
                    or min(
                        t - d[c][s] - k.link[c, p]
                        for p, t in zip(k.pots, timers)
                        if t <= 20
                    )
                    <= margin
                ):
                    add((c,), -16)
    if not choices and h in (3, 5):
        add(tuple(c for c in k.counters if c not in dict(items)), 0)
    return min(choices)[2] if choices else None


@lru_cache(12288)
def constants24(k,s,rev):
    def val(c):
        return k.dist[c].get(s,100000)
    def near(group):
        ans=None;score=100000
        for c in group:
            v=val(c)
            if v<score or v==score and ans is not None and ((c>ans)if rev else(c<ans)):
                ans=c;score=v
        return ans,score
    p,q=k.pots
    return (p,q,val(p),val(q),near(k.counters)[0],near(k.goals)[0],near(k.onions),
        tuple((c,val(c),k.link[c,p],k.link[c,q]) for c in k.plates if val(c)<100000))

def direct24(k,s,h,peer_plate,a,b,mode):
    rev=mode==1
    p,q,dp,dq,f,g,onion,plates=constants24(k,s,rev)
    if h==9:return g
    margin,progress,pref=TRAITS[mode]
    if h==3 or h==5:
        if h==3:
            x=(progress*(a-21)+(k.pot_cost[p]*.6 if pref else 0))+dp if a>20 else 200000
            y=(progress*(b-21)+(k.pot_cost[q]*.6 if pref else 0))+dq if b>20 else 200000
        else:
            x=.4*a+dp if a<=20 else 200000
            y=.4*b+dq if b<=20 else 200000
        if x>=100000 and y>=100000:return f
        if x==y:return max(p,q) if rev else min(p,q)
        return p if x<y else q
    need=a>20 or b>20
    best,d=onion if need else (None,100000)
    d+=2
    if (a<=20 or b<=20) and not peer_plate and pref!=2:
        for c,v,l0,l1 in plates:
            if not need or (a<=20 and a-v-l0<=margin) or (b<=20 and b-v-l1<=margin):
                if v-16<d or v-16==d and ((c>best) if rev else(c<best)):
                    best=c;d=v-16
    return best

class Planner(Cross):
    @staticmethod
    def walk(k, i, style, stage, state, g, limit):
        if limit >= 22:
            return Planner.segment24(k,i,style,stage,state,g,limit)[:3]
        end, score, seq, hits = Planner.segment24(k, i, style, stage, state, g, 22)
        if len(seq) <= limit:
            return end, score, seq
        return seq[limit][0], sum(h < limit for h in hits), seq[:limit]

    @staticmethod
    @lru_cache(24576)
    def segment24(k, i, style, stage, state, g, limit):
        path = []
        hits = []
        count = 0
        j = 1 - i
        blocked = None
        policy = k.first[g] if g is not None else None
        if stage and g in k.pots and state[i + 2] == 5:
            policy = serve(k, g, state[i], state[4][k.pots.index(g)])
        for t in range(limit):
            s, q = state[i], state[j]
            a = policy[s] if policy is not None else 4
            b = intent(k, state, j, style)
            nex = k.moves[q][b] // 4
            if a < 4:
                if blocked is not None:
                    alt = k.detour(s, blocked, g)
                    if alt >= 0:
                        a = alt
                if k.moves[s][a] // 4 == nex:
                    alt = k.detour(s, nex, g)
                    if alt >= 0:
                        a = alt
                        blocked = nex
                    elif style == STATIC:
                        break
                    elif nex == q // 4:
                        a = retreat(k, s, nex)
                    else:
                        a = 4
            path.append((state, a))
            if a != 5 and b != 5:
                ms, mq = k.moves[s][a], k.moves[q][b]
                if ms//4 == mq//4 or (ms//4 == q//4 and mq//4 == s//4):
                    ms, mq = (s & ~3) | (ms & 3), (q & ~3) | (mq & 3)
                p0,p1 = (mq,ms) if i else (ms,mq)
                nxt = (p0,p1,state[2],state[3],advance17(state[4]),state[5])
                r = 0
            else:
                nxt, r = step(k, state, b, a) if i else step(k, state, a, b)
            count += r
            if r: hits.extend([t]*r)
            changed = nxt[i + 2] != state[i + 2]
            state = nxt
            if changed:
                break
        if not path:
            path.append((state, 4))
            state, _ = step(k, state, 4, 4)
        return state, count, path, hits


def plan(k, i, z, style, remaining, depth, width, stage):
    return search24(k,i,z,style,min(remaining,1+depth),depth,width,stage)


@lru_cache(4096)
def search24(k, i, z, style, remaining, depth, width, stage):
    actor = Planner(0, i)
    actor.style = style
    actor.k = k
    actor.horizon = depth
    actor.beam = width
    actor.cost = 0.026
    actor.terminal = 0.84
    actor.preference = 0.003
    actor.stage = stage
    return actor.search(z, remaining)


@lru_cache(8192)
def journeys(k, pose, block):
    """Shortest interaction paths to every usable face, avoiding a static cook."""
    queue = [(pose, ())]
    visited = {pose}
    out = {}
    for s, path in queue:
        obj = s // 4 + (-k.w, k.w, 1, -1)[s % 4]
        if obj in k.first:
            out.setdefault(obj, []).append((s, path + (5,)))
        for a, t in enumerate(k.moves[s][:4]):
            if t // 4 != block and t not in visited:
                visited.add(t)
                queue.append((t, path + (a,)))
    return out


@lru_cache(1024)
def alone(k, block, state, horizon):
    """Beam over stove loading and delivery events for a passive teammate."""
    # Abstract interaction paths permit direct simulation of waits at a pot.
    s, h, ts, items = state
    width = 8
    beam = [(state, 0, (), 0)]
    best = (0, -1000, ())
    seen = {}
    for _ in range(29):
        nodes = {}
        for (s, h, ts, items), count, path, area in beam:
            paths = journeys(k, s, block)
            need = max(ts) > 20
            ready = min(ts) <= 20
            if h == 1:
                targets = (
                    (k.onions if need else ())
                    + (k.plates if ready else ())
                    + tuple(
                        c
                        for c, m in items
                        if m == 9 or m == 3 and need or m == 5 and ready
                    )
                )
            elif h == 9:
                targets = k.goals
            else:
                targets = tuple(c for c, t in zip(k.pots, ts) if (h == 3) == (t > 20))
                if not targets:
                    targets = tuple(
                        sorted(
                            (
                                c
                                for c in k.counters
                                if c in paths and c not in dict(items)
                            ),
                            key=lambda c: len(paths[c][0][1]),
                        )[:2]
                    )
            for c in targets:
                pot = k.pots.index(c) if c in k.pots else -1
                if pot >= 0:
                    hold = 9 if h == 5 else 1
                    later = items
                elif c in k.counters:
                    loose = dict(items)
                    if h == 1:
                        hold = loose.pop(c)
                    else:
                        loose[c] = h
                        hold = 1
                    later = tuple(sorted(loose.items()))
                elif c in k.onions:
                    hold, later = 3, items
                elif c in k.plates:
                    hold, later = 5, items
                else:
                    hold, later = 1, items
                added = int(c in k.goals)
                total = count + added
                for face, route in paths.get(c, ()):
                    ticks = max(len(route), ts[pot] + 1 if pot >= 0 and h == 5 else 0)
                    end = len(path) + ticks
                    if end > horizon:
                        continue
                    times = tuple(
                        (23 if h == 5 else (19 if v == 21 else v - 1))
                        if j == pot
                        else max(0, v - ticks)
                        if v <= 20
                        else v
                        for j, v in enumerate(ts)
                    )
                    key = face, hold, times, later
                    if seen.get((key, total), 1000) <= end:
                        continue
                    seen[key, total] = end
                    moves = path + (4,) * (ticks - len(route)) + route
                    if added and (total, -end) > best[:2]:
                        best = total, -end, moves
                    bonus = area + added * (horizon - end)
                    estimate = (
                        total
                        + sum(
                            0.195 * (23 - t) if t > 20 else 0.59 + 0.009 * (20 - t)
                            for t in times
                        )
                        + {1: 0, 3: 0.10, 5: 0.04, 9: 0.85}[hold]
                    )
                    score = estimate - 0.02 * end + 0.0002 * bonus
                    if key not in nodes or nodes[key][0] < score:
                        nodes[key] = (score, (key, total, moves, bonus))
        if not nodes:
            break
        beam = [n for _, n in sorted(nodes.values(), key=lambda row: -row[0])[:width]]
    return best[2]


class Robust:
    def __init__(self, k, role, option):
        self.k = k
        self.i = role
        self.option = option
        self.prev = None
        self.scores = [0.0] * 7
        self.n = 0
        self.moves = 0
        self.changes = 0
        self.wait = 0
        self.plan = []
        self.ctrl = Controller(option, True, True, 0)
        self.error = 0.0
        self.solo = []
        self.mode = 0
        self.repeats = 0
        self.partner = Controller(option, True, True, 0)
        self.partner.k = k
        self.pred_error = 0.0
        self.pred_save = None

    def observe(self, z):
        """Score predicted transitions once before selecting an action."""

        i = self.i
        j = 1 - i
        k = self.k
        if self.prev is not None:
            old = self.prev
            self.moves += old[j] != z[j]
            self.changes += old[j + 2] != z[j + 2]
            self.wait = self.wait + 1 if z[2:] == old[2:] else 0
            self.repeats = (
                self.repeats + 1 if old[i] == z[i] and z[2:] == old[2:] else 0
            )
            for style in range(7):
                b = intent(k, old, j, style)
                u, _ = step(k, old, *((b, self.last) if i else (self.last, b)))
                self.scores[style] = self.scores[style] * 0.992 + int(
                    u[j] != z[j] or u[j + 2] != z[j + 2]
                )
            self.mode = min(range(7), key=self.scores.__getitem__)
            rate = min(self.scores) * 0.008 / (1 - 0.992**self.n)
            acts = (self.pred_save, self.last) if i else (self.last, self.pred_save)
            pred, _ = step(k, old, *acts)
            self.pred_error = 0.992 * self.pred_error + int(
                pred[j] != z[j] or pred[j + 2] != z[j + 2]
            )
            # Require a close match as well as an advantage over the
            # independently routed models. No teammate identity is supplied.
            prediction_rate = self.pred_error * 0.008 / (1 - 0.992**self.n)
            if (
                self.n >= 10
                and self.pred_error + 1.4 < min(self.scores)
                and prediction_rate < 0.095
            ):
                self.mode = self.option + COORDINATED
                rate = prediction_rate
            self.error = rate
            if self.n >= 8 and self.moves < 0.12 * self.n:
                self.mode = STATIC
            elif self.n >= 16 and rate > 0.46 and self.changes < 0.048 * self.n:
                self.mode = WANDER
        self.pred_save = self.partner.act(_view(k, z, self.n), j)
        self.n += 1
        self.prev = z

    def track(self, z, our_action):
        """Record a turn controlled by a different planner."""
        self.observe(z)
        self.last = our_action
        self.plan.clear()
        self.solo.clear()

    def policy(self, z, remaining):
        self.observe(z)
        return self.choose(z, remaining)

    def choose(self, z, remaining):
        """Use after observe() if an external gate is deciding online."""
        i, k = self.i, self.k
        j = 1 - i
        style = self.mode
        if style in (STATIC, WANDER) and not k.bridge:
            block = z[j] // 4 if style == STATIC or self.repeats > 2 else -1
            if self.solo and self.solo[-1][0] != (z[i], z[i + 2], z[4], z[5]):
                self.solo.clear()
            if not self.solo:
                moves = alone(
                    k, block, (z[i], z[i + 2], z[4], z[5]), min(remaining, 118)
                )
                u = z
                for a in moves[:28]:
                    self.solo.append(((u[i], u[i + 2], u[4], u[5]), a))
                    if k.moves[u[i]][a] // 4 == u[j] // 4:
                        break
                    u, _ = step(k, u, *((4, a) if i else (a, 4)))
                self.solo.reverse()
            if self.solo:
                _, a = self.solo.pop()
                if k.moves[z[i]][a] // 4 == z[j] // 4:
                    self.solo.clear()
                self.last = a
                return a
        if self.plan:
            v, a = self.plan[-1]
            if z != v and (
                style != WANDER
                or v[i] != z[i]
                or v[2:] != z[2:]
                or k.moves[z[i]][a] // 4 == z[j] // 4
            ):
                self.plan.clear()
        if not self.plan:
            depth, width, stage = (
                (102, 9, True)
                if style == STATIC
                else ((80, 6, True) if style == WANDER else (67, 8, True))
            )
            self.plan = list(
                reversed(
                    plan(k, i, z, style, min(remaining, depth + 1), depth, width, stage)
                )
            )
        if self.plan and self.wait < 28:
            _, a = self.plan.pop()
        else:
            self.plan.clear()
            a = self.ctrl.act(decode(k, z, 400 - remaining), i)
        self.last = a
        return a
