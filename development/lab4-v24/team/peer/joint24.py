"""Rebuild paired comparisons against frozen V22-S with whole-map resampling."""
from collections import defaultdict
from pathlib import Path
from random import Random
from result24 import D, group, load
import json
import sys

SUITES = {
    "fit": (0, 12, 2, 192),
    "test": (12, 24, 2, 192),
    "transfer": (36,54,2,144),
    "alley-dev": (90,96,1,48),
    "alley-test": (96,102,2,96),
}
N_BOOT = 5000


def summarize(rr):
    delta = [r["delta"] for r in rr]
    cooks = defaultdict(list)
    for r in rr:
        cooks[r["board"]].append(r["delta"])
    clusters = [(len(d),sum(d)) for d in cooks.values()]
    bootstrap = Random(290371)
    trials = []
    for _ in range(N_BOOT):
        samples = bootstrap.choices(clusters,k=len(clusters))
        counts,diffs = zip(*samples)
        trials.append(sum(diffs)/sum(counts))
    trials.sort()
    return dict(
        games=len(rr),
        boards=len(cooks),
        baseline=sum(r["base"] for r in rr),
        candidate=sum(r["new"] for r in rr),
        change=sum(delta),
        mean_change=round(sum(delta)/len(rr),6),
        wins=sum(x>0 for x in delta),
        draws=sum(x==0 for x in delta),
        losses=sum(x<0 for x in delta),
        zero_before=sum(r["base"]==0 for r in rr),
        zero_after=sum(r["new"]==0 for r in rr),
        map_interval=[round(trials[125],5),round(trials[-126],5)],
    )


def main(variant,ref):
    pairs=[]
    for label,(lo,hi,n,expected) in SUITES.items():
        start=len(pairs)
        for path in sorted(D.glob(f"*-{n}-{variant}-0.dat")):
            j,name=path.stem.split("-")[:2]
            if not lo<=int(j)<hi:
                continue
            base=load(D/f"{j}-{name}-{n}-{ref}-0.dat")
            out=load(path)
            assert base["map"] == out["map"]
            assert len(base["scores"])==len(out["scores"])==n*2
            for ix,(a,b) in enumerate(zip(base["scores"],out["scores"])):
                assert base["traces"][ix][0][:6]==out["traces"][ix][0][:6]
                assert sum(r[8] for r in out["traces"][ix])==b
                pairs.append(dict(suite=label,board=int(j),family=base["map"]["family"],
                    partner=name,cohort=group(name),role=ix//n,trial=ix%n,base=a,new=b,delta=b-a))
        assert len(pairs)==start+expected,(label,start,len(pairs))
    tables={}
    for tag in [*SUITES,"regular","combined"]:
        selected=[r for r in pairs if tag=="combined" or r["suite"]==tag or
                  tag=="regular" and r["suite"] in ("fit","test")]
        groups=defaultdict(list)
        for r in selected:
            groups["all"].append(r)
            groups[r["family"]].append(r)
            groups[r["cohort"]].append(r)
            if r["cohort"]!="Rule":
                groups["learned"].append(r)
        tables[tag]={k:summarize(rows)for k,rows in groups.items()}
        print(tag,tables[tag]["all"],flush=True)
    obj=dict(variant=variant,reference=ref,bootstrap_samples=N_BOOT,results=tables,pairs=pairs)
    (Path(__file__).parent/f"combined-{variant}-{ref}.json").write_text(json.dumps(obj,indent=1))


if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else "lastcall24",sys.argv[2] if len(sys.argv)>2 else "v22")

