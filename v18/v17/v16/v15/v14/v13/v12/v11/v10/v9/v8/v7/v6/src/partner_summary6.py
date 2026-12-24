"""Unweighted paired cross-play episodes, excluding self and all rule agents."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

from legacy6 import R, V, fields, original
from arena.common import write_json
from evaluate import sha


def read(name):
    return json.loads((R / "logs" / (name + ".json")).read_bytes())


def paired():
    zoo = [read("zoo-" + v) for v in ("v5","v6")]
    for i,(a,b) in enumerate(zip(*(u["rows"] for u in zoo), strict=True)):
        if a["partner"] != "self":
            yield "public" if i < 70 else "new", a, b
    archive=read("legacy6")
    old=defaultdict(list)
    for name,_,spec,rows in original():
        old[name].extend(rows)
    for k in old:
        for a,b in zip(old[k],archive["suites"][k],strict=True):
            if a["partner"]=="neural":
                yield "public" if k=="heldout-current" else "new",a,b


def main():
    groups=defaultdict(list)
    unique=set()
    for split,a,b in paired():
        assert all(a[k]==b[k] for k in fields)
        key=(split,a["map"],a["role"],a["partner"])
        assert key not in unique and a["role"] in (0,1)
        unique.add(key)
        data=np.asarray([a["orders"],b["orders"]])
        assert data.shape==(2,16)
        for name in ("all",split, a["partner"],"role"+str(a["role"]),a["family"], "layout/"+a["map"]):
            groups[name].append(data)
    assert len(unique)==160 and len(groups["public"])==len(groups["new"])==80
    summary={}
    for name,arrs in groups.items():
        a,b=np.concatenate(arrs,axis=1)
        diff=b-a
        summary[name]=dict(pairs=int(a.size),v5=float(a.mean()),v6=float(b.mean()),
                           delta=float(diff.mean()),net=int(diff.sum()),
                           wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum()),
                           zero=[int((x==0).sum()) for x in (a,b)])
    files=["zoo-v5","zoo-v6","legacy6"]
    write_json(R/"logs/partner-summary6.json",dict(groups=summary,
               sources={k:sha(R/"logs"/(k+".json")) for k in files}))
    print(summary["all"])

if __name__=="__main__": main()

