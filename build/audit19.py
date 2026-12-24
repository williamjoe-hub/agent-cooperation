"""Check a freshly rebuilt candidate and reproduce the summary numbers and replays."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import subprocess,hashlib,sys,json,os
R=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(folder,script,args=()):
    p=subprocess.run([sys.executable,'-E','-B','build/'+script+'.py',*args],cwd=folder,
                     stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if p.returncode:
        print(p.stdout[-2700:].decode(errors='replace'))
        p.check_returncode()
    print(script,'ok',flush=True)
if __name__=='__main__':
    assert __debug__
    with TemporaryDirectory(dir=R/'build') as td:
        f=Path(td).resolve()
        with ZipFile(R/'reproduction.zip') as z:
            assert all(not Path(name).is_absolute() and '..' not in Path(name).parts for name in z.namelist())
            z.extractall(f)
        check(f,'rebuild19')
        sig=json.loads((R/'logs/integration.json').read_bytes())['archive']
        assert sha(f/'oj.zip')==sha(R/'oj.zip')==sig
        check(f,'scores19')
        for script in ['checkpg19','repeat19','other19','blind19','hold19','outside19','reserve19','final19','locked19','lastrooms19','newrooms19','rooms19']:
            check(f,script,['stats'])
        check(f,'contrast19')

        check(f,'replays19')
        check(f,'notes19')
        for name in ('logs/summary.json','logs/contrast.json','logs/rooms.json','logs/lastrooms.json','logs/newrooms.json','build/validation/locked.json','build/validation/reserve.json','build/validation/final.json','logs/hold.json','logs/outside.json','build/validation/summary.json',
                    'build/validation/replications.json','build/validation/external.json','build/validation/blind.json','data.js','replay.html','README.md'):
            assert sha(f/name)==sha(R/name),name
        print('Rebuilt and verified',sig)



