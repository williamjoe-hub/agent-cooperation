"""Collect comparison vectors and local unsubmitted evaluation assets."""
from pathlib import Path
import json,zipfile
from registration import prepare
from assay import D,R,WARM,RULE,CHECK,GARDEN,RESERVE,sha,save,read
from tabulate import APPETIZERS,SAMPLED
ROOT=D/'supper'/'replay'
def bundle(name,files):
    path=ROOT/(name+'.zip')
    with zipfile.ZipFile(path,'w')as z:
        for f in sorted(files):
            assert D in f.resolve().parents
            item=zipfile.ZipInfo(f.relative_to(D).as_posix(),date_time=(2026,12,27,0,0,0))
            item.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(item,f.read_bytes())
    print(path.name,path.stat().st_size,sha(path))
    return path
def main():
    prepare()
    ROOT.mkdir(exist_ok=True,parents=True)
    mode=['base','delta','supper']
    scores=[]
    for group,names in (('troupe',RULE+APPETIZERS),('gallery',WARM),('postcard',CHECK+GARDEN+RESERVE+SAMPLED+RULE)):
        scores.extend(D/group/(name+'-'+m+'.json')for name in names for m in mode)
        scores.extend((D/group).glob('comparison-*.json'))
    assert all(f.exists() for f in scores)
    scripts=[D/f for f in ('assay.py','newwarm.py','newpeers.py','bench.py','paired.py','tabulate.py','registration.py','integrity.py')]
    artifacts=[D/'gallery'/'pg24_12-supper.t0.json',D/'gallery'/'pg24_12-supper.json']
    for n in GARDEN:
        artifacts.extend(D/'stockroom'/n/f for f in ('provenance.json','rl9.npz','rl9.json','map9.json'))
    for n in RESERVE:artifacts.extend(D/'freshpool'/(n+e)for e in ('.json','.npz'))
    files=[bundle('scores',scores),bundle('replay',scripts+artifacts)]
    (ROOT/'check_scores.py').write_bytes((D/'check_scores.py').read_bytes())
    save(ROOT/'archives.json',{p.name:sha(p)for p in files})
if __name__=='__main__':main()
