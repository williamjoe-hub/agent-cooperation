from setup26 import *
s=(WORK/'sunrise26.py').read_text()
s=s.replace('from stock25 import choices','from stock25 import choices\nfrom wave26 import collection')
a=s.index("    entries = proposals")
b=s.index("    if len(k.floor)",a)
s=s[:a]+'''    stations = k.onions + k.plates + k.pots + k.goals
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
''' +s[b:]
s=s.replace('if t == 13:',"if t == 13 and getattr(self, 'future', None):")
(WORK/'aurora26.py').write_text(s)
from wake26 import dataset
from sunrise26 import first_plan as old
from aurora26 import first_plan as new
ids=[]
for j in range(150):
    if j%5==4:continue
    k,*_=dataset(j)
    q=new(k)
    if q is None or q==old(k):continue
    print(j,q)
    ids.append(j)
(WORK/'aurora.ids').write_text(' '.join(map(str,ids)))

