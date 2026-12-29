"""Test requiring sustained consensus before an expert switch. V23 remains unchanged."""
from lab23 import *
import shutil,subprocess
F=R/'revised'
if __name__=='__main__':
    for d in ('src','logs'):(F/d).mkdir(exist_ok=True,parents=True)
    a=freeze(R/'src')
    shutil.copytree(R/'src',F/'src',dirs_exist_ok=True)
    p=F/'src/response23.py'
    s=p.read_text(encoding='utf8')
    t="""    if m in (1,4,6,9):
        # Reject isolated posterior spikes. Losing a few steps is cheaper than
        # interfering with a stable division of work.
        mode=1 if pg<=.045 and pose+direct>=.92 else 2 if rule>=.86 and pg<.04 else 0
        if mode==getattr(r,'current23',None):
            r.consensus23+=1
        else:
            r.current23=mode
            r.consensus23=1
        if not mode or r.consensus23<7:return keep()
"""
    assert s.count('    if r.stall>=6')==1
    p.write_bytes(s.replace('    if r.stall>=6',t+'    if r.stall>=6').encode())
    subprocess.run([sys.executable,'-E','-B',str(F/'src/freeze.py')],check=True)
    sig=freeze(F/'src')
    with zipfile.ZipFile(R/'oj.zip')as u,zipfile.ZipFile(F/'oj.zip')as v:
        assert u.namelist()==v.namelist() and [n for n in u.namelist() if u.read(n)!=v.read(n)]==['response23.py']
    save(F/'logs/integration.json',dict(archive=sig,parent=a,boards=[1,4,6,9],script=sha(Path(__file__))))

