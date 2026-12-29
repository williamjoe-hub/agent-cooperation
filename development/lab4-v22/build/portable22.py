"""Rebuild and verify hashes from a new, isolated directory containing only this archive."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys,zipfile,subprocess,json,hashlib
R=Path(__file__).resolve().parents[1]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
if __name__=='__main__':
    with TemporaryDirectory(prefix='cook22-')as tmp:
        root=Path(tmp)
        with zipfile.ZipFile(R/'reproduction.zip')as z:
            for name in z.namelist():
                assert not Path(name).is_absolute() and '..' not in Path(name).parts
            z.extractall(root)
        for command in (['build/rebuild22.py'],['build/check22.py'],['build/scores22.py','--release']):
            print('testing',command,flush=True)
            subprocess.run([sys.executable,'-E','-B',*command],cwd=root,check=True)
        checks={}
        for name in ('oj.zip','revised/oj.zip','release/oj.zip'):
            checks[name]=sha(root/name)
            assert checks[name]==sha(R/name)
        assert (root/'release/logs/summary.json').read_bytes()==(R/'release/logs/summary.json').read_bytes()
        print("Rebuilt",checks)
        (R/'logs/portable.json').write_text(json.dumps(checks,indent=1),encoding='utf8')

