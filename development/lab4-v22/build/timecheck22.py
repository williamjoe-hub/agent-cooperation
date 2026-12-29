"""Repeat cold starts on maps which were slow while the training pool was active."""
from lab22 import *
from tempfile import TemporaryDirectory
import subprocess
def main():
    measurements=read(R/'logs/cold22.json')
    fingerprint=freeze(R/'src')
    assert measurements['archive']==fingerprint
    maps=layouts()[10:]+[generate(f,s) for f in FAMILIES for s in (9215891,9215892)]
    records=[]
    with TemporaryDirectory() as temp:
        with zipfile.ZipFile(R/'oj.zip')as z:z.extractall(temp)
        for layout,a in zip(maps,measurements['rows'],strict=True):
            assert layout['id']==a['layout']
            j=int(np.argmax(a['seconds']))
            if max(a['seconds'])<2.9:continue
            detail=[]
            for rep in range(3):
                out=subprocess.run([sys.executable,'-E','-B',str(D/'cost22.py'),str(Path(temp).resolve())],input=json.dumps(layout),text=True,capture_output=True)
                if out.returncode:raise RuntimeError(out.stderr)
                detail.append(json.loads(out.stdout))
            entry=dict(layout=layout['id'],step=j,wall=a['seconds'][j],cpu=a['cpu'][j],repeat=[max(d['seconds'])for d in detail],rec=detail)
            print(entry['layout'],entry['step'],entry['wall'],entry['cpu'],entry['repeat'],flush=True)
            records.append(entry)
    save(R/'logs/timecheck.json',dict(archive=fingerprint,rows=records))
if __name__=='__main__':
    if '--release' in sys.argv:R=R/'release'
    main()
