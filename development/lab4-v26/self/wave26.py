"""Choose complementary storage routes for each pot and schedule the extra work."""
from functools import lru_cache
from stock25 import choices
from pick2 import propose
from slope25 import Team as Prior, start
from dynamics import encode
from sparse26 import Flow


@lru_cache(16)
def collection(k):
    by_kind = {h: [] for h in (1, 2, 3)}
    for value, c, h, *_ in choices(k):
        by_kind[h].append(c)
    grouped = {}
    def record(name, arms):
        data = {}
        for c, h in arms:
            data[c] = data.get(c, 0) | (1 << h)
        grouped[name] = tuple(sorted(data.items()))
    for name in ('opp', 'oos', 'oss', 'ooss', 'oops'):
        arms = []
        for h in (1, 2, 3):
            for c in by_kind[h][:name.count('.ops'[h])]:
                arms.append((c, h))
        record(name, arms)
    for h, src, dst in ((1, k.onions, k.pots), (2, k.plates, k.pots), (3, k.pots, k.goals)):
        arms = []
        for o in src:
            for p in dst:
                candidates = []
                for c in k.counters:
                    u = k.link[o, c]
                    v = k.link[c, p]
                    cost = u + v + 0.30 * (u if h == 3 else v) + 0.1 * abs(u - v)
                    candidates.append((cost, c))
                if candidates:
                    arms.append((min(candidates)[1], h))
        extra = 3 if h == 1 else 1
        if by_kind[extra]:
            arms.append((by_kind[extra][0], extra))
        record('reach' + '.ops'[h], arms)
    return grouped


@lru_cache(16)
def programs(k):
    plans = collection(k)
    base = k.onions + k.plates + k.pots + k.goals
    counts = {c:sum(d == 1 for d in k.dist[c].values()) for c in base + k.counters}
    size = sum(counts[c] for c in base)
    cost = len(k.floor) + size
    walls = [c for c in k.counters if counts[c] > 1]
    multi = not k.ring and len({c % k.w for c in walls}) >= 2
    selected = []
    used = {v for v, slots in propose(k) if slots >= len(v)}
    def add(name, limit=320000, food=2, dishes=2, early=23, slots=2):
        setting = plans[name]
        if not setting or setting in used:
            return
        if cost + sum(counts[c] for c, h in setting) > 64:
            return
        used.add(setting)
        selected.append((name, setting, limit, food, dishes, early, slots))
    if multi:
        far_plate = max(k.link[k.plates[0], p] for p in k.pots)
        far_onion = min(k.link[k.onions[0], p] for p in k.pots)
        far_soup = min(k.link[p, k.goals[0]] for p in k.pots)
        if far_plate >= 10 and far_onion >= 6:
            add('reachp', 440000, 3, 2, 23, 3)
        elif far_soup >= 7 and far_plate >= 8 and size <= 6:
            add('reachs', 350000)
        elif far_onion >= 6 and counts[k.plates[0]] > 1:
            add('opp', 390000)
        else:
            add('reacho', 480000, 3, 2, 23, 3)
        if size <= 7:
            add('reacho', 270000)
            add('reachs', 250000)
        return tuple(selected[:2 if size <= 7 else 1])
    if k.ring:
        add('reacho', 320000)
        if size <= 6:
            add('oos', 310000, 2, 1, 21)
    elif walls:
        add('ooss', 530000, 2, 1, 23)
    else:
        add('reacho', 240000)
        add('oss', 280000)
    return tuple(selected[:2])


@lru_cache(1)
def schedule(k, i):
    _, setting, limit, food, dishes, early, slots = programs(k)[i]
    return Flow(k, setting, food, dishes, early, slots, 0, limit)


def advance(net, stage):
    if net.ready or net.failed:
        return
    upto = (stage + 1) * 56000
    if not net.closed:
        q = min(upto, net.cap) - len(net.rank)
        if q > 0:
            net.expand(q)
    if net.closed and not net.failed:
        if net.table is None:
            net.prepare()
        due = 31 if stage == 12 else (stage - 8) * 8
        if due > net.solved:
            net.solve(due - net.solved)


class Team(Prior):
    def pair(self, obs):
        action = super().pair(obs)
        t = obs['step']
        if t < 35 or not getattr(self, 'future', None):
            return action
        offset = t - start(self.k) - 18
        if offset < 0:
            return action
        plans = programs(self.k)
        i, stage = divmod(offset, 13)
        if i >= len(plans):
            if i == len(plans) and stage == 0:
                schedule.cache_clear()
            return action
        net = schedule(self.k, i)
        advance(net, stage)
        if stage == 12 and net.ready and t < len(self.actions):
            old = self.actions[t:]
            new = net.improve(encode(self.k, obs), old, 400 - t, self.option)
            if new is not old:
                self.actions = self.actions[:t] + new
                return list(self.actions[t])
        return action

