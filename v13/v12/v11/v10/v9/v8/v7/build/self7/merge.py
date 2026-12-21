"""Join new public-map plans to V5 with the first-interaction expansion of src/retime.py.
Backward search and the coverage routine below are inherited from our V5 code.
"""
from run import D,S,kitchen,initial,step,maps as MAPS
from coord import load_library, distance, connect
import json, numpy as np, argparse, hashlib, time
def recheck(k, poses, actions):
    z = (*poses, 1, 1, (23, 23), ())
    deliveries = []
    for t, ab in enumerate(actions):
        z, r = step(k, z, *divmod(ab, 6))
        deliveries.extend([t + 1] * r)
    return deliveries


def backward(k, poses, actions, idx):
    # Before its first interaction, cook idx only needs to avoid the other cook.
    n = next((t for t, a in enumerate(actions) if divmod(a, 6)[idx] == 5), 0)
    if not n:
        return
    z = (*poses, 1, 1, (23, 23), ())
    other = [z[1 - idx] // 4]
    for a in actions[:n]:
        z, r = step(k, z, *divmod(a, 6))
        other.append(z[1 - idx] // 4)
    goal = z[idx]
    frontier = {goal: []}
    for t in reversed(range(n)):
        new = {}
        partner = divmod(actions[t], 6)[1 - idx]
        for s, moves in k.moves.items():
            if s // 4 == other[t]:
                continue
            for a, nxt in enumerate(moves[:5]):
                if nxt not in frontier:
                    continue
                if s // 4 == other[t + 1] and nxt // 4 == other[t]:
                    continue
                new[s] = [6 * partner + a if idx else 6 * a + partner] + frontier[nxt]
                break
        frontier = new
    for s, commands in frontier.items():
        start = list(poses)
        start[idx] = s
        yield tuple(start), commands + actions[n:]


def coverage(k, entries, quota):
    # Exact fraction of uniform ordered starts reaching quota, with both headings.
    poses = np.array(sorted(k.moves))
    mask = poses[:, None] // 4 != poses[None, :] // 4
    ok = np.zeros_like(mask)
    for (a, b), ticks, path in entries:
        if len(ticks) < quota:
            continue
        left, right = distance(k, a), distance(k, b)
        limit = 400 - ticks[quota - 1]
        i = np.array([left.get(s, 999) <= limit for s in poses])
        j = np.array([right.get(s, 999) <= limit for s in poses])
        ok |= i[:, None] & j[None, :]
    # Resolve the upper bound only on starts where collision matters.
    from coord import route

    exact = 0
    for i, j in zip(*np.nonzero(mask & ok)):
        s, t = int(poses[i]), int(poses[j])
        for (a, b), ticks, path in entries:
            if len(ticks) < quota:
                continue
            limit = 400 - ticks[quota - 1]
            if distance(k, a).get(s, 999) > limit or distance(k, b).get(t, 999) > limit:
                continue
            if route(k, (s, t), (a, b), limit) is not None:
                exact += 1
                break
    return [int(exact), int(mask.sum())]


def build(i, arr, extra=()):
    k = kitchen(initial(MAPS[i], 0))
    tag = str(i)
    rows = [
        (tuple(s), [a for a in ticks if a < 999], actions)
        for s, ticks, actions in zip(
            arr["poses" + tag].tolist(),
            arr["orders" + tag].tolist(),
            arr["move" + tag].tolist(),
        )
    ]
    best = max(len(t) for s, t, a in rows)
    cache = {}

    def add(s, t, a):
        key = tuple(
            s[j]
            if next((divmod(u, 6)[j] for u in a if divmod(u, 6)[j] != 4), 4) == 5
            else -(s[j] // 4)
            for j in range(2)
        )
        if key in cache and cache[key][1][-1] <= t[-1]:
            return
        if recheck(k, s, a[: t[-1]]) != t:
            return
        cache[key] = (s, t, a[: t[-1]])

    for s, t, a in rows:
        if len(t) == best:
            add(s, t, a)
    old = {key: t[-1] for key, (_, t, _) in cache.items()}
    for s, t, a in list(extra) + list(cache.values()):
        if len(t) != best:
            continue
        for j in (0, 1):
            add(s, t, a)
            for ss, aa in backward(k, s, a, j):
                add(ss, t, aa)
    new = [x for key, x in cache.items() if x[1][-1] < old.get(key, 999)]
    for s, t, a in new:
        rows.append((s, t, a))
    arr["poses" + tag] = np.asarray([s for s, t, a in rows], np.int16)
    arr["orders" + tag] = np.asarray(
        [t + [999] * (36 - len(t)) for s, t, a in rows], np.int16
    )
    arr["move" + tag] = np.asarray(
        [a + [28] * (400 - len(a)) for s, t, a in rows], np.uint8
    )
    return len(new), best, min(t[-1] for _, t, a in rows if len(t) == best)




def expand(idx,records,reference,out):
    tic=time.perf_counter()
    data=dict(np.load(reference))
    obs=initial(MAPS[idx],0)
    k=kitchen(obs)
    q=(data['orders'+str(idx)]<999).sum(axis=1).max().item()
    options=[]
    for row in records:
        if row['index']!=idx:continue
        start=tuple(row['start']);p=row['path']
        acts=[int(a)*6+int(b) for a,b in zip(p[::2],p[1::2])]
        ticks=recheck(k,start,acts)
        assert ticks==row['times']
        if len(ticks)<q:continue
        options.append((start,ticks,acts))
        rev=[x//6+6*(x%6) for x in acts]
        if recheck(k,start[::-1],rev)==ticks:
            options.append((start[::-1],ticks,rev))
    count,quota,finish=build(idx,data,options)
    assert count>0
    np.savez_compressed(out,**data)
    old=load_library(reference)[tuple(map(tuple,obs["objects"]))]
    new=load_library(out)[tuple(map(tuple,obs["objects"]))]
    for pos,orders,actions in zip(*(data[v+str(idx)].tolist() for v in ('poses','orders','move'))):
        times=[x for x in orders if x<999]
        assert recheck(k,pos,actions[:times[-1]])==times
    rec=dict(index=idx,quota=quota,options=len(options),added=count,first=finish)
    print('selected',rec,flush=True)
    rec.update(before=coverage(k,old,quota),after=coverage(k,new,quota))
    print('legal starts',rec['before'],rec['after'],flush=True)
    rec['seconds']=time.perf_counter()-tic
    return rec

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('--names',nargs='+',default=['batch','bneck'])
    p.add_argument('--out',default='skills7')
    args=p.parse_args()
    raw=[r for n in args.names for r in json.loads((D/(n+'.json')).read_bytes())['rows']]
    ref=S/"skills.npz"
    out=D/(args.out+'.npz')
    rec=expand(7,raw,ref,out)
    rec.update(args=vars(args),sha256=hashlib.sha256(out.read_bytes()).hexdigest(),reference=hashlib.sha256(ref.read_bytes()).hexdigest())
    (D/(args.out+'.json')).write_text(json.dumps(rec,indent=2))

