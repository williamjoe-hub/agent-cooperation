"""Recreate the V22 archive from saved learned policies. Does not depend on the original workspace."""
from pathlib import Path
import sys,subprocess,hashlib,json,zipfile
R=Path(__file__).resolve().parents[1]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    record=json.loads((R/'logs/integration.json').read_bytes())
    archive=R/'base/oj.zip'
    assert digest(archive)==record['base']
    with zipfile.ZipFile(archive)as z:
        for n in z.namelist():
            assert Path(n).name==n
            f=archive.parent/n
            if not f.exists():f.write_bytes(z.read(n))
            assert f.read_bytes()==z.read(n)
    subprocess.run([sys.executable,'-E','-B',str(R/'build/integrate22.py')],check=True)
    assert digest(R/'oj.zip')==record['archive']
    revised=json.loads((R/'revised/logs/integration.json').read_bytes())
    subprocess.run([sys.executable,'-E','-B',str(R/'build/refine22.py')],check=True)
    assert digest(R/'revised/oj.zip')==revised['archive']
    selected=json.loads((R/'release/logs/integration.json').read_bytes())
    subprocess.run([sys.executable,'-E','-B',str(R/'build/focus22.py'),'build'],check=True)
    assert digest(R/'release/oj.zip')==selected['archive']
    print("All archives match the frozen submissions.")
if __name__=='__main__':main()
