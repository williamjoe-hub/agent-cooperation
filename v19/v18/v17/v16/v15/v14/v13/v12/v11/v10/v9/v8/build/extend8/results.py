from pathlib import Path
import json
D=Path(__file__).resolve().parent
out={}
for g in ('init','stall','carry','check'):
    p=D/(g+'.json')
    if not p.exists(): continue
    rows=json.loads(p.read_bytes())
    done=out[g]={}
    for idx in sorted(set(r['idx'] for r in rows)):
        by_map=done[idx]={}
        for mod in rows[0]['rows']:
            v=[]
            for r in rows:
                if r['idx']!=idx:continue
                v.extend([b-a for a,b in zip(r['rows']['0'],r['rows'][mod],strict=True)])
            by_map[mod]=dict(n=len(v),net=sum(v),wins=sum(x>0 for x in v),losses=sum(x<0 for x in v))
        print(g,idx,{k:b['net'] for k,b in by_map.items()})
(D/'summary.json').write_text(json.dumps(out,indent=2))
