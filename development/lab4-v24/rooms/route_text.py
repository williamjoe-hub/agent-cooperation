# This fragment is joined to the planner module by the offline build.
USEFUL = (12, 21, 30, 39, 14, 23, 41)


@lru_cache(1)
def book():
    with np.load(Path(__file__).with_name("banquet24.npz"), allow_pickle=False) as data:
        return {
            name[2:]: (data[name], data["i_" + name[2:]], data["a_" + name[2:]])
            for name in data.files if name.startswith("b_")
        }


def lookup(table, code):
    """The low three bits store the action. The high word indexes the row range."""
    if table is None:
        return
    buckets, offsets, moves = table
    prefix = code >> 29
    j = int(buckets.searchsorted(np.uint64(prefix)))
    if j == len(buckets) or int(buckets[j]) != prefix:
        return
    row = moves[int(offsets[j]):int(offsets[j+1])]
    value = (code & 0x1fffffff) << 3
    idx = int(row.searchsorted(np.uint32(value)))
    if idx < len(row) and int(row[idx]) >> 3 == value >> 3:
        return int(row[idx]) & 7


def state_key(k, z, i, kind):
    """Remove only facings that cannot affect the next meaningful interaction."""
    s, b, h, g, pots, items = z[i], z[1-i], z[2+i], z[3-i], z[4], z[5]
    if len(items) > 4 or (kind not in ("cool", "bring") and any(v == 9 for _,v in items)):
        return
    normal, free, front = lane24.pose_map(k)
    cell = front[s]
    if cell in k.counters:
        present = any(x == cell for x,v in items)
        keep = cell in USEFUL and (h != 1 or g != 1)
        if h == 1:
            keep |= present
        elif not present and len(items) < 4:
            if h == 3:
                keep |= max(pots) <= 20
            elif h == 5:
                keep |= min(pots) > 20 or g == 5
    else:
        keep = (
            (h == 1 and cell in (9,61))
            or (h == 9 and cell == 17)
            or (h in (3,5) and cell in (6,32) and (h == 5 or pots[int(cell == 32)] > 20))
        )
    if not keep:
        s = free[s]
    if kind == "pose":
        b = normal[b]
    stock = 0
    for x,v in reversed(items):
        stock = (stock << 8) | x | (128 if v == 5 else 64 if v == 9 else 0)
    return (
        (stock << 30) | (s << 22) | (b << 14) | (min(3,h>>1) << 12)
        | (min(3,g>>1) << 10) | (pots[0] << 5) | pots[1]
    )


def style(e):
    """Evidence from compatible actions and two model-free movement priors."""
    s, r, w = e.sense24, e.track24, e.record24
    if r.t < 10:
        return 0, False
    err = min(s.loss) / r.t
    prob = s.prob[6]
    skills = flight24.profile(e, s, r)
    raw = skills[4] + skills[5]
    fit = max(r.fit.cum[3:]) / max(1,r.fit.n)
    features = w.stat.features()
    warm = features[0]
    scratch = skills[5] > .63 or (features[5] > .125 and skills[5] > .31)
    if (err > .19 and raw > .80 and (prob > .73 or fit < -1.10 or warm > fit - .23)
            or err > .45 and fit < -1.0):
        return 2, scratch
    if err > .16 and raw > .60 and (prob > .50 or fit < -.95 or warm > fit - .18):
        return 1, scratch
    return 0, scratch


def response(e):
    r, s, est = e.room_r24, e.sense24, e.room_like24
    n = est.n
    if n < 5 or r.stall >= 5 or r.repeat >= 5 or r.freeze >= 24:
        return
    pose, distance, direct = est.cum[3:]
    top = max(pose, distance, direct)
    rule = max(est.cum[:3])
    x, y, z = s.lp
    errors = min(s.loss)
    if errors <= max(1,.095*s.n) and rule >= top - 2.35:
        if y >= max(x,z) + 1.25 and s.n > 5:
            return "bring"
        return "cool"
    if errors < 2:
        return
    if n >= 6 and direct > max(pose, distance, rule + 1.2) and top / n > -.99:
        return "direct"
    if top < rule + 1.4 or top/n < -1.15:
        return
    if n < 15 and (top/n < -.96 or r.error() > .52):
        return
    if n > 16 and top/n < -.78 and s.prob[6] > .83:
        return
    if n > 15 and r.error() > .47:
        return
    if distance + min(1.7, 23/n) >= max(direct,pose):
        return "distance"
    return "direct" if direct > pose else "pose"


def choose(e, obs, prior):
    """Keep the original traffic handler's observation state up to date first."""
    if not hasattr(e,"room_r24") or e.track24.t < 8 or style(e)[0]:
        return prior
    kind = response(e)
    if kind is None:
        return prior
    code = state_key(e.k, e.sense24.previous, e.role, kind)
    if code is None:
        return prior
    policies = book()
    move = None
    remaining = obs["remaining"]
    if code < (1 << 56) and 0 < remaining <= 126:
        move = lookup(policies.get(kind + "_finish"), code | (remaining << 56))
    if move is None:
        move = lookup(policies[kind], code)
    if move is None:
        return prior
    e.response.reset_motion()
    e.exchange.clear()
    e.room_r24.last = move
    return move


def action(e, obs, gate, prior):
    """Respect the established contingency branch and its fallback decision."""
    if not hasattr(e, "tureen24"):
        e.tureen24 = Guard()
    plan = e.tureen24
    sense = e.sense24
    plan.watch(e.k, sense.previous, e.role, sense.last)
    strength, scratch = style(e)
    active = e.track24.t >= 16 and strength >= 2 and not scratch
    if active and not gate:
        proposed = plan.plan(e.k, sense.previous, e.role, obs["remaining"])
        if proposed is not None:
            return proposed
    else:
        plan.plans = None
    return prior
