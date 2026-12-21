"""Read both V6 development panels and report raw paired changes and family-equal changes."""
from pathlib import Path
from statistics import mean
from collections import defaultdict
import json
HERE=Path(__file__).resolve().parent
panels=[json.loads((HERE/f).read_bytes()) for f in ("first.json","second.json")]
assert panels[0]["archive_sha256"]==panels[1]["archive_sha256"]
rows=[]
for panel in panels:
    assert len(panel["results"])==30
    for task in panel["results"]:
        for r in task["rows"]:
            a,b=r["pair"]
            rows.append(dict(gen=panel["generation_seed"],partner=task["style"],layout=task["layout"]["id"],family=task["layout"]["family"],split=task["split"],side=r["role"],old=a["orders"],new=b["orders"],d=b["orders"]-a["orders"],oldcoord=a["special_coord"],newcoord=b["special_coord"]))
assert len(rows)==240
def summarize(label,data):
    families=defaultdict(list)
    for x in data:families[x["family"]].append(x["d"])
    print(label,len(data),round(mean(x["old"] for x in data),4),round(mean(x["new"] for x in data),4),sum(x["d"] for x in data),sum(x["d"]>0 for x in data),sum(x["d"]<0 for x in data),sum(x["oldcoord"] for x in data),sum(x["newcoord"] for x in data),round(mean(map(mean,families.values())),5))
print("panel pairs baseline candidate delta_total wins losses coord_old coord_new family_weighted_delta")
summarize("all",rows)
for key in ("partner","gen","split","side","family"):
    for name in sorted(set(r[key] for r in rows)):
        summarize(name,[r for r in rows if r[key]==name])
for partner in ("team","neural"):
    for split in ("public","new"):
        summarize(partner+"-"+split,[r for r in rows if r["partner"]==partner and r["split"]==split])
