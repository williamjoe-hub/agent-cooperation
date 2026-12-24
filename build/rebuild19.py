"""Rebuild the archived V18 and the candidate from the frozen weights."""
from pathlib import Path
import subprocess,hashlib,shutil,json,sys,zipfile
R=Path(__file__).resolve().parents[1]
Q=R/'v18' if (R/'v18').exists() else R.parent/'lab4-v18'
def call(cwd,script):
    subprocess.run([sys.executable,'-E','-B',script],cwd=cwd,check=True)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
    E=json.loads((R/'logs/integration.json').read_bytes())
    if Q==R/'v18':
        call(Q,'build/rebuild18.py')

    source=Q/'oj.zip'
    assert digest(source)==E['base']
    (R/'base').mkdir(exist_ok=True)
    shutil.copyfile(source,R/'base/oj.zip')
    with zipfile.ZipFile(source) as z:z.extractall(R/'base')
    call(R,'build/integrate19.py')
    assert digest(R/'oj.zip')==E['archive']
    assert json.loads((R/'logs/integration.json').read_bytes())==E
    print('Verified',E['archive'])



