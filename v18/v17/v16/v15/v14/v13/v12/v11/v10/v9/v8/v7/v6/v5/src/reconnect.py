"""Bridge from a stochastic deviation into a high-return region of the response table."""

from cross import predict
import numpy as np
from dynamics import step
from collections import deque


def search(table, k, z, i, style, encode, limit=220):
    # Explore through the time-dependent teammate model, up to a fixed
    # number of states for the whole search. Compare discounted returns.
    keys, actions, values = table
    best = 0.0
    choice = ()
    found = 99
    seen = {z}
    q = deque([(z, 0.0, 1.0, ())])
    j = 1 - i
    while q and limit:
        at, r, factor, path = q.popleft()
        limit -= 1
        d = len(path)
        if d > min(14, found + 3):
            break
        if d:
            key = encode(at, i)
            if key >= 0:
                p = keys.searchsorted(np.uint64(key))
                if p < len(keys) and int(keys[p]) == key:
                    value = r + factor * float(values[p])
                    if value > best:
                        best = value
                        choice = path
                        found = min(found, d)
                    continue
        b = predict(k, at, j, style)
        s = at[i]
        for a in (5, 0, 1, 2, 3, 4):
            if a < 4 and k.moves[s][a] == s:
                continue
            u, x = step(k, at, *((b, a) if i else (a, b)))
            if u in seen or (a == 5 and u[i + 2] == at[i + 2]):
                continue
            if a == 5 and at[i + 2] == 9 and u[5] != at[5] and not x:
                continue
            seen.add(u)
            q.append((u, r + factor * x, factor * 0.982, path + ((at, a),)))
    return choice
