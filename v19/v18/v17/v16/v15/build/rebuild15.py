"""Rebuild the archived V14 and the candidate from the frozen weights."""
from pathlib import Path
import subprocess,hashlib,shutil,json,sys,zipfile
R=Path(__file__).resolve().parents[1]
Q=R/'v14' if (R/'v14').exists() else R.parent/'lab4-v14'
def call(cwd,script):
    subprocess.run([sys.executable,'-E','-B',script],cwd=cwd,check=True)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
    E=json.loads((R/'logs/integration.json').read_bytes())
    if Q==R/'v14':call(Q,'build/rebuild14.py')
    source=Q/'oj.zip'
    assert digest(source)==E['base']
    (R/'base').mkdir(exist_ok=True)
    shutil.copyfile(source,R/'base/oj.zip')
    with zipfile.ZipFile(source) as z:z.extractall(R/'base')
    call(R,'build/integrate15.py')
    assert digest(R/'oj.zip')==E['archive']
    assert json.loads((R/'logs/integration.json').read_bytes())==E
    print('Verified',E['archive'])


