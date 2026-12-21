"""Verify 60,000 policy actions using independently saved layer 259.
Run python -B src/rebuild5.py to generate the backup witnesses and launch this audit.
"""

import json, numpy as np
from cross import predict
from dynamics import step, initial, decode
from core import kitchen
from responder import encode_key, load_values
from policy_lib import greedy


class clean:
    def random(self):
        return 1


g = clean()


def unpack(id, k):
    i = id >> 60
    stock = id >> 34 & 0xFFFFFF
    inv = (id >> 13 & 7) * 2 + 1, (id >> 10 & 7) * 2 + 1
    pos = (id >> 25 & 511, id >> 16 & 511)
    items = []
    while stock:
        items.append((stock & 127, 5 if stock & 128 else 3))
        stock >>= 8
    pots = (id >> 5 & 31, id & 31)[: len(k.pots)]
    return (*pos[:: 1 - 2 * i], *inv[:: 1 - 2 * i], pots, tuple(items)), i


rng = np.random.default_rng(7353)
table = load_values("src/values.npz")
methods = np.load("src/gate.npz")["choice"]
for number, spec in enumerate(json.load(open("public-maps.json"))):
    discount = 0.994 if methods[number] == 1 else 0.982
    obs = initial(spec, 12)
    k = kitchen(obs)
    keys, act, q = table[tuple(map(tuple, obs["objects"]))]
    with np.load(
        "build/%s_%d_prev.npz" % ("longq" if methods[number] else "baseq", number)
    ) as previous:
        lookup = previous["key"]
        values = previous["q"]
    n = 6000
    errors = out = big = 0
    deltas = []
    rdiff = 0
    for counter, r in enumerate(rng.choice(len(keys), n, replace=False)):
        id = int(keys[r])
        z, i = unpack(id, k)
        assert id == encode_key(z, i)
        a = int(act[r])
        b = predict(k, z, 1 - i, 0)
        if counter < 200 and greedy(decode(k, z, 80), 1 - i, g, "balanced") != b:
            rdiff += 1
        v, reward = step(k, z, *((b, a) if i else (a, b)))
        nxt = encode_key(v, i)
        idx = lookup.searchsorted(np.uint64(nxt)) if nxt >= 0 else len(lookup)
        if idx == len(lookup) or int(lookup[idx]) != nxt:
            assert reward == float(q[r]) == 1
            out += 1
            continue
        diff = float(q[r]) - reward - discount * float(values[idx])
        deltas.append(diff)
        errors += abs(diff) > 0.009
        big += abs(diff) > 0.5
    assert not errors and not rdiff
    print(
        spec["id"],
        len(keys),
        out,
        errors,
        big,
        np.round(np.percentile(deltas, [0, 5, 95, 100]), 4),
        rdiff,
    )
