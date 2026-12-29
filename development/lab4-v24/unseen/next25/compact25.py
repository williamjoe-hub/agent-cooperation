"""Create optimized copies of the *frozen* exact solvers, keeping release sources intact."""
from pathlib import Path
D=Path(__file__).resolve().parent
root=D/'compact'
root.mkdir(exist_ok=True)
TEMPLATE="""
# Separate navigation styles can alternate across the two simultaneously evaluated
# roles. Retain up to six small graphs, at most three full graphs' worth of states.
_GRAPHS = {}


def graph(k, i, style, stage):
    key = k, i, style, stage
    g = _GRAPHS.pop(key, None)
    if g is None:
        g = Graph(k, i, style, stage)
    size = len(g.z) + sum(len(other.z) for other in _GRAPHS.values())
    while _GRAPHS and (len(_GRAPHS) >= 6 or size > @LIMIT@):
        size -= len(_GRAPHS.pop(next(iter(_GRAPHS))).z)
    _GRAPHS[key] = g
    return g


graph.cache_clear = _GRAPHS.clear
"""
def produce(name,limit):
    src=(D/name).read_text(encoding='utf-8-sig')
    def swap(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    swap('graph = lru_cache(3)(Graph)',TEMPLATE.strip().replace('@LIMIT@',str(limit)))
    swap('pools = [{} for _ in range(h + 1)]','pools = [None] * (h + 1)')
    swap('pools[0][idx] = (0, idx, 0, 0, 0.0, None, None)','pools[0] = {idx: (0, idx, 0, 0, 0.0, None, None)}')
    swap('seen = [{} for _ in range(2 * h + 3)]','seen = [None] * (2 * h + 3)')
    swap('    for slot, pool in enumerate(pools):','''    values, arcs, grow, states = g.values, g.arcs, g.grow, g.z
    for slot, pool in enumerate(pools):''')
    swap('        for node in sorted(pool.values(), key=key, reverse=True)[:width]:','''        frontier = pool.values()
        if len(pool) > 1 or width < 1:
            frontier = sorted(frontier, key=key, reverse=True)[:width]
        for node in frontier:''')
    swap('            base = g.values[state]','            base = values[state]')
    swap('            edges = g.arcs[state]','            edges = arcs[state]')
    swap('                edges = g.grow(state)','                edges = grow(state)')
    swap('clipped(g.z[state], changes, h - t)','clipped(states[state], changes, h - t)')
    swap('                if visited.get(child, 999) <= dt:', '''                if visited is None:
                    visited = seen[count] = {}
                elif visited.get(child, 999) <= dt:''')
    swap('                target = pools[max(slot + 1, dt // 6)]','''                # Allocate only the time buckets reached by this beam.
                bucket = dt // 6
                if bucket <= slot:
                    bucket = slot + 1
                target = pools[bucket]
                if target is None:
                    target = pools[bucket] = {}''')
    swap('                old = target.get(child)','                prior = target.get(child)')
    swap('                if old is None or old[0] < rank:','                if prior is None or prior[0] < rank:')
    if name=='rapid25.py':
        # Memoize the obstacle-free first move together with the chosen station.
        # The original motion helper remains available for differential testing.
        swap('def target(k, q, v, h, timers, items, mode):','def instruction(k, q, v, h, timers, items, mode):')
        swap("    return min(choices)[2] if choices else None","""    if not choices:
        return None, 4, q
    c = min(choices)[2]
    a = k.first[c][q]
    return c, a, k.moves[q][a]


def target(k, q, v, h, timers, items, mode):
    return instruction(k, q, v, h, timers, items, mode)[0]""")
        swap("""            b = motion(k, q, s // 4, v, h, ts, it, style)
        elif style >= COORDINATED:""","""            station, b, other = instruction(k, q, v, h, ts, it, style)
            if b < 4 and other // 4 == s // 4:
                b = k.detour(q, s // 4, station)
                if b < 0:
                    b = 4
                other = k.moves[q][b]
        elif style >= COORDINATED:""")
        swap("""            b = intent(k, z, 1 - i, style)
        else:
            b = 4
        other = k.moves[q][b]""","""            b = intent(k, z, 1 - i, style)
            other = k.moves[q][b]
        else:
            b, other = 4, q""")
    compile(src,name,'exec')
    (root/name).write_text(src,encoding='utf8')
if __name__=='__main__':
    produce('express25.py',495000)
    produce('rapid25.py',150000)


