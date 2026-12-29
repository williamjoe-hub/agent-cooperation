"""Restore the m9 planner inputs to a fresh directory and rerun the five policies."""
from pathlib import Path
import hashlib,zipfile,subprocess,os,json,sys
D=Path(__file__).resolve().parent
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    info=json.loads((D/'planner-inputs.json').read_bytes())
    archive=D/'planner-inputs.zip'
    assert sha(archive)==info['sha256']
    run=D/'run'
    run.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive)as z:
        for name,expected in info['files'].items():
            path=(run/name).resolve()
            assert run.resolve() in path.parents
            if not path.exists():z.extract(name,run)
            assert sha(path)==expected
    work=run/'rooms'
    tmp=work/'tmp';tmp.mkdir(exist_ok=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             PYTHONDONTWRITEBYTECODE='1',TMP=str(tmp),TEMP=str(tmp))
    def command(*args):
        subprocess.run([sys.executable,'-B',*args],cwd=work,env=env,check=True)
    command('train_cellar.py','truss','grill','cellar','atrium','swift')
    for name in ('truss','grill','cellar','atrium','swift'):
        record=json.loads((run/'records'/(name+'.fitjson')).read_bytes())
        for f,h in record['outputs'].items():
            if sha(work/f)!=h:print('training output hash differs',f)
    command('surface.py','potluck','bring=truss','cool=grill','distance=cellar','pose=atrium','direct=swift')
    command('pantry.py','banquet24','potluck')
    got=sha(work/'banquet24.npz')
    print(got, 'expected',info['output'])
    assert got==info['output']
if __name__=='__main__':main()
