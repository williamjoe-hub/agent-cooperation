"""Split deterministic interaction-graph construction across adjacent steps."""
from functools import lru_cache
from heapq import heappop, heappush
import branch15
import joint11
import replan14
import work_self
from early24 import Team as Prior
from pair22 import area, eligible
from swarmteam import _potential

SOLVERS = (joint11, work_self, replan14, branch15)


def expand(k, solver, mode, cap, state):
    C, eta, gamma, ids, ptr, pending, seen, frontier = state
    edges = SOLVERS[solver].edges
    scale = .98 if solver < 2 else 1.
    while frontier and len(ids) < cap:
        _, t, orders, z = heappop(frontier)
        i = ids[z] = len(ids)
        ptr.append(len(pending))
        used = set()
        for nxt, n, path in edges(k, z, mode):
            x, y = C[nxt[0]], C[nxt[1]]
            flip = x > y
            child = (y, x, nxt[3], nxt[2], nxt[4], nxt[5]) if flip else (x, y) + nxt[2:]
            if child in used:
                continue
            used.add(child)
            if child not in seen:
                seen.add(child)
                h, count = t + len(path), orders + n
                rank = h * scale - eta * (count + _potential(k, child, 2, 0) / 9) * gamma
                heappush(frontier, (rank, h, count, child))
            pending.append((i, child, n, path, flip))
        if not used:
            pending.append((i, z, 0, (), False))


@lru_cache(maxsize=1)
def first_half(k, solver, mode, cap):
    contact = joint11.options(k)[mode][1] if solver == 0 and mode >= 0 else -1
    C = joint11.canon(k, contact)
    if solver == 3:
        nodes = branch15.starts(k, C)
        eta = min(35, max(19, 3.1 * min(k.pot_cost.values()) + 7))
        gamma = .95
    else:
        source = next(iter(k.dist[k.onions[0]]))
        floor = dict.fromkeys(C[s] for s in k.dist[k.onions[0]] if s // 4 != source // 4)
        nodes = sorted((source, s, 1, 1, (23, 23), ()) for s in floor)
        eta = min(39, max(19, 3.7 * min(k.pot_cost.values()) + 6))
        gamma = (.97 if mode != 4 else 1.03) if solver == 2 else (.92 if mode < 0 else .82)
    state = (C, eta, gamma, {}, [], [], set(nodes), [(-100, 0, 0, u) for u in nodes])
    expand(k, solver, mode, cap * 3 // 5, state)
    return state


def finish(k, solver, mode, cap):
    # Resume an independent copy of the static graph search. The cache
    # contains no trajectory, order history or random state from an episode.
    C, eta, gamma, ids, ptr, pending, seen, frontier = first_half(k, solver, mode, cap)
    state = (C, eta, gamma, ids.copy(), ptr.copy(), pending.copy(), seen.copy(), frontier.copy())
    expand(k, solver, mode, cap, state)
    return state[3:6]


STAGES = {6: (0, 0, 17500), 8: (0, 1, 17500), 10: (0, -1, 16300),
          12: (1, 1, 11900), 14: (2, 4, 14400), 16: (3, 5, 10800)}


def needed(k, solver, mode):
    if solver == 0:
        menu = joint11.options(k)
        return (bool(menu) and menu[0][2] and
                (mode < 0 or len(menu) > mode and menu[mode][0] >= 1 and menu[mode][2]))
    return solver != 2 or area(k) in (1, 3)


class Team(Prior):
    def pair(self, obs):
        t = obs['step']
        args = STAGES.get(t)
        if (args and self.k is not None and self.start == 0 and t < len(self.actions)
                and eligible(self.k) and needed(self.k, args[0], args[1])):
            first_half(self.k, *args)
        return super().pair(obs)

