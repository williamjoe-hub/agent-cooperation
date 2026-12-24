"""Save summary and final paths for the offline layout searches."""
from inspect12 import *
records={}
for f in sorted(D.glob("run*.log")):
    key=f.stem[3:]
    seq=(D/f"out{key}.dat").read_text().splitlines()
    out=dict(log=f.read_text().splitlines(),final=seq[-1] if seq else None)
    records[key]=out
records['win6']=dict(final=(D/'win6.dat').read_text().splitlines()[-1])
(D/'runs12.json').write_text(json.dumps(records,indent=1),encoding='utf-8')

