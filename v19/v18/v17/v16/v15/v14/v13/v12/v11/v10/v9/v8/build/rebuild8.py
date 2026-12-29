"""From the unpacked project rebuild V7-S first, and then V8 without retraining."""
from pathlib import Path
import shutil,sys,zipfile,json,hashlib,subprocess
R=Path(__file__).resolve().parents[1]
O=R/'v7' if (R/'v7').is_dir() else R.parent/'lab4-v7'
def run(root,*args):subprocess.run([sys.executable,'-E','-B',*args],cwd=root,check=True,stdout=subprocess.DEVNULL)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    current=json.loads((R/'logs/integration.json').read_bytes())
    if O==R/'v7':
        run(O,'src/freeze.py')
        run(O,'build/recheck7.py')
        run(O,'build/polish7.py','--rebuild')
    path=O/'stable/oj.zip'
    assert sha(path)==current['base']
    (R/'base').mkdir(exist_ok=True)
    shutil.copyfile(path,R/'base/oj.zip')
    with zipfile.ZipFile(path) as z:z.extractall(R/'base')
    run(R,'build/integrate8.py')
    assert current==json.loads((R/'logs/integration.json').read_bytes())
    assert sha(R/'oj.zip')==current['archive']
    if (R/'logs/release.json').is_file():
        latest=json.loads((R/'logs/release.json').read_bytes())
        run(R,'build/refine.py')
        assert sha(R/'refined/oj.zip')==latest['archive']
        print("Verified release",latest['archive'])
    print('Verified V7-S and V8',current['base'],current['archive'])
if __name__=='__main__':main()
