"""Reconstruct V10 from a byte-checked V9-R inference bundle."""
from lab10 import *
import subprocess,shutil
S=R/'src'
def replace(s,old,new):
    assert s.count(old)==1
    return s.replace(old,new)
if __name__=='__main__':
    base=freeze(R/'base')
    assert base==read(D/'design.json')['base']
    with zipfile.ZipFile(R/'base/oj.zip')as z:
        names=set(z.namelist())
        for name in names:
            assert Path(name).name==name
            (S/name).write_bytes(z.read(name))
    for new in ('routes10/routes10.py','routes10/extra10.npz','transpose10.py','decision10.py'):
        n=Path(new).name
        shutil.copyfile(D/new,S/n)
        names.add(n)
    t=(S/'submission.py').read_text(encoding='utf8')
    t=replace(t,'from handoff8 import Team','from transpose10 import Team\nimport routes10')
    t=replace(t,'        root = Path(artifact_dir)','        root = Path(artifact_dir)\n        self.bonus = load_library(root / "extra10.npz")')
    t=replace(t,'            self.plan = connect(self.k, encode(self.k, obs), entries)','''            self.plan = connect(self.k, encode(self.k, obs), entries)
            extra = agent.bonus.get(tuple(map(tuple, obs["objects"])))
            if extra:
                self.plan = routes10.improve(self.k, encode(self.k, obs), self.plan, extra)''')
    (S/'submission.py').write_bytes(t.encode())
    t=(S/'responder.py').read_text(encoding='utf8')
    t=replace(t,'import service8','import service8\nimport decision10')
    t=replace(t,'        return action\n\n    def _react','        return decision10.apply(self,z,remaining,action)\n\n    def _react')
    (S/'responder.py').write_bytes(t.encode())
    (S/'manifest.txt').write_bytes(('\n'.join(sorted(names))+'\n').encode())
    proc=subprocess.run([sys.executable,'-E','-B',str(S/'freeze.py')],capture_output=True,text=True,check=True)
    (R/'logs/manifest.txt').write_bytes(proc.stdout.encode())
    sig=freeze(S)
    save(R/'logs/integration.json',dict(archive=sig,base=base,script=sha(Path(__file__)),files={p:sha(S/p) for p in sorted(names)}))
    print(sig,len(names),(R/'oj.zip').stat().st_size)
