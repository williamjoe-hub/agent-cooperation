"""Partition stalled trajectories by physical resources available on each side."""
import json
from collections import Counter
from functools import lru_cache
from result24 import D,load,group
from pathlib import Path
import sys

@lru_cache(20000)
def resources(grid,s,b):
    w=len(grid[0])
    chars="".join(grid)
    seen={s}
    tile=[s]
    adj=Counter()
    for u in tile:
        for q in (u-w,u+w,u+1,u-1):
            if q==b:continue
            if chars[q]==" ":
                if q not in seen:
                    tile.append(q)
                    seen.add(q)
            else:adj[q]+=1
    return tuple(tile),tuple(adj)

def diagnose(grid,tr,i):
    chars="".join(grid)
    pots=[c for c,v in enumerate(chars) if v=="P"]
    assert len(pots)==2
    def report(a,b):
        part=tr[a:b]
        times=Counter((z[i]//4,z[1-i]//4,z[i+2],z[3-i]) for z in part)
        (s,q,h,v),repeats=times.most_common(1)[0]
        z=next(o for o in part if (o[i]//4,o[1-i]//4,o[i+2],o[3-i])==(s,q,h,v))
        tiles,sites=resources(grid,s,q)
        other,other_sites=resources(grid,q,s)
        food=any(c in sites and t==0 for c,t in zip(pots,z[4]))
        work=any(c in sites and t>20 for c,t in zip(pots,z[4]))
        def inventory(opened):
            return "".join(sorted(chars[c] for c in opened if chars[c]!="W"))
        ours=inventory(sites)
        theirs=inventory(other_sites)
        x=len({t[i]//4 for t in part})
        y=len({t[1-i]//4 for t in part})
        peer_fixed=Counter(t[1-i]//4 for t in part).most_common(1)[0][1]
        peer_stiff=Counter(t[1-i] for t in part).most_common(1)[0][1]
        ours_fixed=Counter(t[i]//4 for t in part).most_common(1)[0][1]
        stock={h for c,h in z[5] if c in sites}
        can_load=work and ("O"in ours or h==3 or 3 in stock)
        can_cook=food and ("B"in ours or h==5 or 5 in stock)
        can_serve="X"in ours and (can_cook or h==9 or 9 in stock)
        labels=[]
        if not can_load and not can_cook and not can_serve:labels.append("jobless")
        if len(tiles)<=3:labels.append("small")
        if peer_fixed>=.8*len(part):labels.append("fixed")
        if peer_stiff>=.8*len(part):labels.append("monotone")
        if ours_fixed>=.8*len(part):labels.append("confined")
        if h==9 or v==9 or 9 in stock:labels.append("carrying")
        if "X" in ours and "B"in ours and "P"in ours and "O"in ours:labels.append("independent")
        if food or min(z[4])==0:labels.append("hot")
        if "P"in ours and max(z[4])>20:labels.append("loading")
        if not labels:labels.append("unknown")
        return dict(begin=a,end=b,size=b-a,s=s,q=q,h=h,v=v,pots=z[4],stock=z[5],shared=set(tiles).isdisjoint(other),
            ours=ours,theirs=theirs,our_cells=len(tiles),their_cells=len(other),visits=repeats,
            our_places=x,peer_places=y,our_static=ours_fixed,peer_static=peer_fixed,labels=labels)
    begin=0
    rows=[]
    for t in range(1,len(tr)+1):
        if t==len(tr) or tr[t][4] != tr[t-1][4] or tr[t-1][8]:
            if t-begin>=36:rows.append(report(begin,t))
            begin=t
    return rows

def main(version):
    out=[]
    for p in sorted(D.glob(f"*-{version}-0.dat")):
        d=load(p)
        n=d['n']
        for ix,tr in enumerate(d["traces"]):
            events=diagnose(tuple(d["map"]["grid"]),tr,ix//n)
            out.append(dict(board=d["j"],peer=d["who"],family=d["map"]["family"],cohort=group(d["who"]),
                            role=ix//n,trial=ix%n,n=n,score=d["scores"][ix],events=events))
    totals=Counter()
    bins=Counter()
    for r in out:
        for e in r["events"]:
            totals.update({k:e["size"] for k in e["labels"]})
            bins.update({" ".join(e["labels"]):e["size"]})
    print(version,len(out),sum(bool(r["events"])for r in out),sum(bins.values()))
    print(totals)
    for k,v in bins.most_common(20):print(v,k)
    (Path(__file__).parent/f"locks-{version}.json").write_text(json.dumps(out,indent=1))
if __name__=="__main__":main(sys.argv[1]if len(sys.argv)>1 else "lastcall24")

