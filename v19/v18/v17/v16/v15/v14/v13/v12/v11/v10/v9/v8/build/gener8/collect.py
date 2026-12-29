"""Consolidate raw matched compact-simulator trials; no reference to OJ results."""
from pathlib import Path
import hashlib,json
from compare import summarize,D
groups={'first':['intro','first','flow'],'passage':['passage','testmode'],'confirm':['confirm'],'clear':['clear'],'spread':['spread'],'checkrelease':['checkrelease','pocket'],'extra':['extra']}
expected={'intro':80,'first':96,'flow':64,'passage':120,'testmode':80,'confirm':80,'clear':64,'spread':144,'checkrelease':144,'pocket':72,'extra':96}
def collect():
    labels=[label for vals in groups.values() for label in vals]
    saved=D/'trials.json'
    out=json.loads(saved.read_bytes()) if saved.exists() else {}
    for label in labels:
        j=D/(label+'.jsonl')
        if j.exists():out[label]=[json.loads(line) for line in j.read_text().splitlines()]
        assert len(out[label])==expected[label],label
        for row in out[label]:
            assert len(row['scores'])==row['N']==len(row['flags'])
    result={}
    for group,names in groups.items():
        result[group]=summarize(names)
        print(group,[r for r in result[group] if r['family']==r['name']=='all'])
    saved.write_text(json.dumps(out,separators=(',',':')),encoding='utf8')
    record=dict(groups=groups,scores=result,episodes=sum(r['N'] for name in labels for r in out[name]),sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [*sorted(D.glob('*.py')),saved]})
    (D/'summary.json').write_text(json.dumps(record,indent=2),encoding='utf8')
if __name__=='__main__':collect()
