"""Package skill-independent planner inputs and verification files for local replay."""
from pathlib import Path
from hashlib import sha256
import json,zipfile,sys
D=Path(__file__).resolve().parent
T=D/'supper'/'training'
FILES=('truss','grill','cellar','atrium','swift')
def digest(f):
    return sha256(f.read_bytes()).hexdigest()
def package():
    T.mkdir(exist_ok=True,parents=True)
    srcs={'rooms/'+f:D/f for f in ('surface.py','pantry.py','train_cellar.py')}
    for name in FILES:
        info=json.loads((D/(name+'.fitjson')).read_bytes())
        for f,v in info['inputs'].items():
            src=(D/f).resolve()
            assert D.parent in src.parents
            assert digest(src)==v
            srcs[src.relative_to(D.parent).as_posix()]=src
        for ext in ('.fitjson','.fitlog'):
            srcs['records/'+name+ext]=D/(name+ext)
        for f,v in info['outputs'].items():assert digest(D/f)==v
    for f in ('potluck.json','banquet.log'):srcs['records/'+f]=D/f
    archive=T/'planner-inputs.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as z:
        for name,path in sorted(srcs.items()):
            item=zipfile.ZipInfo(name,date_time=(2026,12,27,0,0,0))
            item.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(item,path.read_bytes())
    manifest={name:digest(path)for name,path in srcs.items()}
    out={'sha256':digest(archive),'files':manifest,'output':digest(D/'banquet24.npz')}
    (T/'planner-inputs.json').write_text(json.dumps(out,sort_keys=True,indent=2),encoding='utf8')
    with zipfile.ZipFile(archive)as z:
        assert z.testzip() is None and all(sha256(z.read(k)).hexdigest()==v for k,v in manifest.items())
    print('planner input',archive.stat().st_size,digest(archive))
if __name__=='__main__':package()
