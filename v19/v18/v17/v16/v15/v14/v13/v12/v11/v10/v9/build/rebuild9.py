"""From the unpacked project rebuild V8-R first, and then V9 without retraining."""
from pathlib import Path
import shutil,sys,zipfile,json,hashlib,subprocess
R=Path(__file__).resolve().parents[1]
O=R/'v8' if (R/'v8').is_dir() else R.parent/'lab4-v8'
def run(root,*args):subprocess.run([sys.executable,'-E','-B',*args],cwd=root,check=True,stdout=subprocess.DEVNULL)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    current=json.loads((R/'logs/integration.json').read_bytes())
    if O==R/'v8':
        run(O,'build/rebuild8.py')
    path=O/'refined/oj.zip'
    assert sha(path)==current['base']
    (R/'base').mkdir(exist_ok=True)
    shutil.copyfile(path,R/'base/oj.zip')
    with zipfile.ZipFile(path) as z:z.extractall(R/'base')
    run(R,'build/integrate9.py')
    assert current==json.loads((R/'logs/integration.json').read_bytes())
    assert sha(R/'oj.zip')==current['archive']
    latest=json.loads((R/'revised/release.json').read_bytes())
    run(R,'build/revise9.py')
    assert latest==json.loads((R/'revised/release.json').read_bytes())
    assert sha(R/'revised/oj.zip')==latest['archive']
    print("Verified V9-R",latest['archive'])
    print('Verified V8-R and V9',current['base'],current['archive'])
if __name__=='__main__':main()
