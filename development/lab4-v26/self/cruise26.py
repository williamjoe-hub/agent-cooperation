"""Schedule an extra set of storage exchanges using both sides of each empty trip."""
from wave26 import *
from exchange26 import proposals
from slope25 import Team as Legacy


@lru_cache(16)
def programs(k):
    plans = collection(k).copy()
    plans.update(proposals(k))
    base = k.onions + k.plates + k.pots + k.goals
    counts = {c:sum(d == 1 for d in k.dist[c].values()) for c in base + k.counters}
    size = sum(counts[c] for c in base)
    cost = len(k.floor) + size
    walls = [c for c in k.counters if counts[c] > 1]
    multi = not k.ring and len({c % k.w for c in walls}) >= 2
    selected = []
    used = {v for v, slots in propose(k) if slots >= len(v)}
    maximum = 560000 if size >= 8 else 750000
    def add(name, limit=320000, food=2, dishes=2, early=23, slots=2):
        nonlocal maximum
        setting = plans.get(name)
        if not setting or setting in used or maximum < 120000:
            return
        if cost + sum(counts[c] for c, h in setting) > 64:
            return
        used.add(setting)
        amount = min(maximum, limit)
        maximum -= amount
        selected.append((name, setting, amount, food, dishes, early, slots))
    if multi:
        shared = sum(counts[p] > 1 for p in k.pots)
        if size >= 8:
            if not shared:
                add('oos', 560000)
            if counts[k.onions[0]] == 1:
                add('pair_ops', 510000)
            if shared == 2:
                add('pair_os', 495000)
            add('reacho', 560000, 3, 2, 23, 3)
            add('buffer_ops', 460000)
        else:
            add('pair_os', 255000)
            add('buffer_os', 210000)
            add('reachp', 310000)
            add('reachs', 290000)
    elif k.ring:
        add('reacho', 335000, 3, 2, 23, 3)
        add('pair_os', 285000)
    elif walls:
        add('buffer_os', 220000)
        add('turn_oos', 410000)
        add('turn_ops', 255000)
    else:
        add('buffer_ret', 330000)
        add('reacho', 260000)
    return tuple(selected[:3])


@lru_cache(1)
def schedule(k, i):
    _, setting, limit, food, dishes, early, slots = programs(k)[i]
    return Flow(k, setting, food, dishes, early, slots, 0, limit)


def period(settings):
    limit = settings[2]
    return (limit + 62999) // 63000 + (2 if limit <= 310000 else 3)


def advance(net, stage, rounds):
    if net.ready or net.failed:
        return
    if not net.closed:
        q = min((stage + 1) * 63000, net.cap) - len(net.rank)
        if q > 0:
            net.expand(q)
    if net.closed and not net.failed:
        if net.table is None:
            net.prepare()
        target = 31 if stage + 1 == rounds else max(1, 31 - 8 * (rounds - 1 - stage))
        if target > net.solved:
            net.solve(target - net.solved)


class Team(Legacy):
    def pair(self, obs):
        action = super().pair(obs)
        t = obs['step']
        if t < 35 or not getattr(self, 'future', None):
            return action
        offset = t - start(self.k) - 18
        if offset < 0:
            return action
        for i, settings in enumerate(programs(self.k)):
            length = period(settings)
            if offset >= length:
                offset -= length
                continue
            net = schedule(self.k, i)
            advance(net, offset, length)
            if offset == length - 1 and net.ready and t < len(self.actions):
                old = self.actions[t:]
                new = net.improve(encode(self.k, obs), old, 400 - t, self.option)
                if new is not old:
                    self.actions = self.actions[:t] + new
                    return list(self.actions[t])
            return action
        if offset == 0:
            schedule.cache_clear()
        return action

