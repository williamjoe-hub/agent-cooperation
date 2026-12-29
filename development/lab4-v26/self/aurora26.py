"""Start a two-pot relay before the original long-horizon schedules lock in."""
from functools import lru_cache
from dynamics import encode
from sparse26 import Flow
from slope25 import start
from cruise26 import Team as Legacy
from exchange26 import proposals
from stock25 import choices
from wave26 import collection


@lru_cache(16)
def first_plan(k):
    stations = k.onions + k.plates + k.pots + k.goals
    sizes = {c: sum(d == 1 for d in k.dist[c].values()) for c in stations + k.counters}
    faces = sum(sizes[c] for c in stations)
    if faces >= 8:
        # Leave the opening budget to the ordinary planner on high-degree maps.
        return None
    paths = proposals(k)
    entries = paths['pair_oos']
    cap = 228000
    if min(k.link[k.plates[0], p] for p in k.pots) >= 10:
        # Even the nearer plate round trip takes a whole cooking cycle.
        if len(entries) == 1:
            entries, cap = paths['pair_ops'], 400000
        else:
            entries, cap = collection(k)['reachp'], 255000
    elif faces <= 6 and len(entries) == 2 and len(paths['pair_ops']) == 1:
        # The same slot can carry all three kinds of item when it is idle.
        c, mask = paths['pair_ops'][0]
        if c in dict(entries):
            entries = tuple((p, v | mask if p == c else v) for p, v in entries)
            cap = 352000
    if len(k.floor) + faces + sum(sizes[c] for c, _ in entries) > 64:
        return None
    if not entries or any(not sizes[c] for c, _ in entries):
        return None
    return entries, cap


@lru_cache(1)
def first_graph(k):
    cfg = first_plan(k)
    if cfg is None:
        return None
    entries, cap = cfg
    return Flow(k, entries, 2, 2, 23, 2, 0, cap)


def process(graph, t):
    if graph.ready or graph.failed:
        return
    if not graph.closed:
        target = min(graph.cap, (t - 2) * (graph.cap // 8 + 1))
        remaining = target - len(graph.rank)
        if remaining > 0:
            graph.expand(remaining)
    if graph.closed and not graph.failed:
        if graph.table is None:
            graph.prepare()
        target = 31 if t == 12 else max(1, (t - 9) * 8)
        if target > graph.solved:
            graph.solve(target - graph.solved)


class Team(Legacy):
    def pair(self, obs):
        t = obs['step']
        if t == 13 and getattr(self, 'future', None):
            first_graph.cache_clear()
        action = super().pair(obs)
        if not (3 <= t <= 12) or not getattr(self, 'future', None):
            return action
        graph = first_graph(self.k)
        if graph is None:
            return action
        process(graph, t)
        if t == 12 and graph.ready and t < len(self.actions):
            old = self.actions[t:]
            new = graph.improve(encode(self.k, obs), old, 400 - t, self.option)
            if new is not old:
                self.actions = self.actions[:t] + new
                return list(self.actions[t])
        return action

