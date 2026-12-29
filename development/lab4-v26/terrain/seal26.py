"""Archive the diagnostic controller and install only the audited inference package."""
import guard
guard.pause()
import hashlib,json
from pathlib import Path
D=Path(__file__).resolve().parent
files={'connected26.py','service_graph26.py','aisle_guard26.py'}
def manifest(name):
    return json.loads((D/f'{name}-files.json').read_bytes())
def verify(name):
    directory=D/name
    expected=manifest(name)
    assert files==set(expected)=={p.name for p in directory.iterdir()if p.is_file()}
    assert directory.resolve().parent==D
    for file in files:
        assert hashlib.sha256((directory/file).read_bytes()).hexdigest()==expected[file],file
    return expected
def copy(source,destination):
    spec=verify(source)
    out=D/destination
    out.mkdir(exist_ok=True)
    assert out.resolve().parent==D
    for f in files:
        tmp=out/(f+'.prepared')
        tmp.write_bytes((D/source/f).read_bytes())
        assert hashlib.sha256(tmp.read_bytes()).hexdigest()==spec[f]
        tmp.replace(out/f)
    (D/f'{destination}-files.json').write_text(json.dumps(spec,indent=1),encoding='utf8')
    assert verify(destination)==spec
def main():
    incumbent=verify('release')
    accepted=verify('release2')
    result=json.loads((D/'audit'/'shore26-impact.json').read_bytes())
    assert result['files']==accepted
    for key,games in [('diagnostic',288),('confirmation',384),('terminal_stress',48),('new_rooms',96),('new_rings',96)]:
        assert result['panels'][key]['summary']['all']['games']==games
    assert result['timings']['ticks']>=400*56
    assert json.loads((D/'audit'/'shore26-isolation.json').read_bytes())['files']==accepted
    if not (D/'round1').exists():
        assert incumbent['connected26.py'].startswith('36692ee1')
        copy('release','round1')
    assert verify('round1')['connected26.py'].startswith('36692ee1')
    if incumbent!=accepted:
        assert incumbent==verify('round1')
        copy('release2','release')
    print('sealed',verify('release'))
if __name__=='__main__':main()



