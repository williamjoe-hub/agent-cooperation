"""Audit layer 260 of both contextual tables. Run after context6.py --audit.

The optimum is over actions retained by the training graph, not over all
unobserved states of the environment. Zero-value vertices must be present
in the layer-259 witness, so an absent edge is not treated as a terminal.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from core import kitchen
from cross import predict
from dynamics import decode, initial, step
from policy_lib import greedy
from responder import encode_key

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
SEED, DRAWS, CHECKS = 7353, 4000, 200
GAMMA = 0.994
TABLES = (("deliver6", 1, "delivery"), ("patient6", 2, "patient"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class NoNoise:
    @staticmethod
    def random():
        return 1.0


def unpack(key, k):
    role = key >> 60
    poses = (key >> 25 & 511, key >> 16 & 511)
    hands = ((key >> 13 & 7) * 2 + 1, (key >> 10 & 7) * 2 + 1)
    pots = (key >> 5 & 31, key & 31)[: len(k.pots)]
    stock = key >> 34 & 0xFFFFFF
    items = []
    while stock:
        items.append((stock & 127, 5 if stock & 128 else 3))
        stock >>= 8
    direction = 1 - 2 * role
    z = (*poses[::direction], *hands[::direction], pots, tuple(items))
    if role not in (0, 1) or encode_key(z, role) != key:
        raise ValueError(f"Invalid packed state {key}")
    return z, role


def counter_rules(k):
    """Reconstruct useful counters and search.cpp's legacy turning mask."""
    useful, bits = set(k.bridge), {}

    # The C++ planner uses 50 as its unreachable-distance sentinel.
    def distance(a, b):
        return min(50, k.link[a, b])

    for c in k.counters:
        for p in k.pots:
            for o in k.onions:
                via = distance(o, c) + distance(c, p)
                direct = distance(o, p)
                if via + 1 < direct or (via <= direct + 4 and distance(c, p) <= 4):
                    useful.add(c)
        faces = [s for s, cost in k.dist[c].items() if cost == 1]
        onions = [min(k.dist[o].get(s, 50) for o in k.onions) for s in faces]
        pots = [min(k.dist[p].get(s, 50) for p in k.pots) for s in faces]
        # In search.cpp the same nearO[s] term occurs on both sides.
        shortcut = max(pots) - min(pots) > 1
        if c in k.bridge or (
            not k.feed
            and (
                (shortcut and min(onions) + min(pots) <= 14)
                or (len(k.pots) == 1 and min(pots) <= 4)
            )
        ):
            if len(bits) < 15:
                bits[c] = 1 << (2 * len(bits))
    return useful, bits


def actions(k, z, role, rules, stock):
    """Mirror reaction.cpp::avail, including its filters for turns in place."""
    useful, bits = rules
    pose, hand, timers, items = z[role], z[role + 2], z[4], dict(z[5])
    offsets = (-k.w, k.w, 1, -1)

    def possible(c, turn):
        if c in k.onions or c in k.plates:
            return hand == 1
        if c in k.goals:
            return hand == 9
        if c in k.pots:
            t = timers[k.pots.index(c)]
            return (hand == 3 and t > 20) or (hand == 5 and t <= (5 if turn else 0))
        if c not in k.counters:
            return False
        if turn:
            if c in items or hand in (3, 5):
                return True
            # valid(..., turning=true) uses the old two-bit counter map.
            if c not in bits:
                return False
            occupied = bool(stock & (3 * bits[c]))
            return occupied if hand == 1 else not occupied and pose in k.feed
        if hand == 1:
            return c in items
        if hand not in (3, 5) or c in items or len(items) >= 3:
            return False
        if k.feed:
            return pose in k.feed and c in useful
        return c in useful or (max(timers) <= 20 if hand == 3 else min(timers) > 20)

    if possible(pose // 4 + offsets[pose % 4], False):
        yield 5
    for a, nxt in enumerate(k.moves[pose][:4]):
        if nxt // 4 != pose // 4 or (
            pose != nxt and possible(nxt // 4 + offsets[nxt % 4], True)
        ):
            yield a
    yield 4


def check_map(k, keys, acts, values, witness, spec, style, name, rng, n=DRAWS):
    with np.load(witness, allow_pickle=False) as w:
        domain, prev = w["key"], w["q"]
    tag = f"{spec['id']}/{name}"
    for ids, qs in ((keys, values), (domain, prev)):
        if (
            ids.ndim != 1
            or ids.dtype != np.uint64
            or ids.shape != qs.shape
            or not np.all(ids[1:] > ids[:-1])
            or not np.all(np.isfinite(qs))
            or np.any(qs < 0)
        ):
            raise ValueError(f"{tag}: invalid value table")
    half = len(domain) // 2
    if (
        len(domain) % 2
        or not np.array_equal(domain[:half] | np.uint64(1 << 60), domain[half:])
        or not np.isin(keys, domain, assume_unique=True).all()
    ):
        raise ValueError(
            f"{tag}: layer 259 must include all graph vertices in both roles"
        )
    if (
        acts.shape != keys.shape
        or acts.dtype != np.uint8
        or values.dtype != np.float16
        or prev.dtype != np.float32
        or np.any(acts > 5)
        or np.any(values <= 0)
    ):
        raise ValueError(f"{tag}: invalid actions or precision")

    rules = counter_rules(k)
    indices = rng.choice(len(keys), n, replace=False)
    picks = acts[indices]
    selected = values[indices].astype(np.float64)
    # Zero marks a missing edge. A valid key always includes two nonzero poses.
    ends = np.zeros((n, 6), dtype=np.uint64)
    rewards = np.zeros((n, 6), dtype=np.float32)
    noise = NoNoise()
    differences = []
    for j, row in enumerate(indices):
        key = int(keys[row])
        state, role = unpack(key, k)
        mate = predict(k, state, 1 - role, style)
        if j < CHECKS:
            ref = greedy(decode(k, state, 80), 1 - role, noise, name)
            if mate != ref:
                differences.append(
                    dict(key=key, predicted=int(mate), reference=int(ref))
                )
        for a in actions(k, state, role, rules, key >> 34 & 0xFFFFFF):
            nxt, reward = step(k, state, *((mate, a) if role else (a, mate)))
            if len(nxt[5]) > 3:
                # The graph refuses a fourth counter item from the teammate.
                nxt, reward = step(k, state, *((4, a) if role else (a, 4)))
            target = encode_key(nxt, role)
            if target != key and target >= 0:
                ends[j, a], rewards[j, a] = target, reward
    loc = np.searchsorted(domain, ends).clip(max=len(domain) - 1)
    legal = (ends != 0) & (domain[loc] == ends)
    take = (np.arange(n), picks)
    if not np.all(legal[take]):
        bad = np.flatnonzero(~legal[take])[0]
        raise ValueError(f"{tag}: missing selected edge for {int(keys[indices[bad]])}")
    candidates = np.where(legal, rewards + np.float32(GAMMA) * prev[loc], -np.inf)
    chosen = candidates[take]
    maximum = candidates.max(axis=1)
    # Allow float32 contraction and one final float16 rounding on disk.
    slack = 2 * np.spacing(maximum)
    quant = np.spacing(values[indices]).astype(np.float64) * 0.5
    errors = np.abs(selected - chosen)
    gaps = maximum - chosen
    return dict(
        layout=spec["id"],
        style=name,
        graph_vertices=len(domain),
        table_states=len(keys),
        witness_sha256=digest(witness),
        sampled=n,
        checked_edges=int(legal.sum()),
        zero_successors=int(np.count_nonzero(prev[loc[take]] == 0)),
        checked_partner=min(CHECKS, n),
        partner_errors=len(differences),
        partner_examples=differences[:3],
        bellman_errors=int((errors > quant + slack).sum()),
        suboptimal=int((gaps > slack).sum()),
        max_quantization_error=float(errors.max()),
        max_action_gap=float(gaps.max()),
    )


def audit(stem, style, name, maps):
    path = BUILD / f"{stem}.npz"
    rng = np.random.default_rng(SEED + style)
    result = []
    with np.load(path, allow_pickle=False) as npz:
        for i, spec in enumerate(maps):
            obs = initial(spec, 12)
            if not np.array_equal(npz[f"board{i}"], obs["objects"]):
                raise ValueError(f"{stem}: wrong grid at index {i}")
            row = check_map(
                kitchen(obs),
                npz[f"key{i}"],
                npz[f"a{i}"],
                npz[f"q{i}"],
                BUILD / f"{stem}_{i}_prev.npz",
                spec,
                style,
                name,
                rng,
            )
            print(
                name,
                spec["id"],
                row["sampled"],
                row["checked_edges"],
                "errors",
                row["bellman_errors"],
                row["suboptimal"],
                row["partner_errors"],
                flush=True,
            )
            result.append(row)
    return dict(sha256=digest(path), seed=SEED + style, maps=result)


def main():
    maps = json.loads((ROOT / "public-maps.json").read_bytes())
    if len(maps) != 10:
        raise ValueError("Expected ten public layouts")
    tables = {stem: audit(stem, style, name, maps) for stem, style, name in TABLES}
    fields = (
        "sampled",
        "checked_edges",
        "checked_partner",
        "bellman_errors",
        "suboptimal",
        "partner_errors",
    )
    totals = {
        k: sum(row[k] for t in tables.values() for row in t["maps"]) for k in fields
    }
    ok = not any(totals[k] for k in ("bellman_errors", "suboptimal", "partner_errors"))
    report = dict(
        passed=ok,
        discount=GAMMA,
        layer=260,
        previous_layer=259,
        source_sha256=digest(Path(__file__)),
        totals=totals,
        tables=tables,
    )
    (BUILD / "qverify6.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(totals)
    if not ok:
        raise SystemExit("Contextual value audit failed. Inspect build/qverify6.json.")


if __name__ == "__main__":
    main()
