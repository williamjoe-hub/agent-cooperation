"""Rebuild deployable V7 modules and copy the selected training products."""
from pathlib import Path
import shutil,json
R=Path(__file__).resolve().parents[1]
V=R/'v6/src'
S=R/'src'
B=R/'build'
S.mkdir(exist_ok=True)
def code(p): return p.read_text(encoding='utf-8-sig')
def save(name,s):
    if name.endswith('.py'):compile(s,name,'exec')
    (S/name).write_bytes(s.encode('utf8'))
def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
for name in code(V/'manifest.txt').split()+['verify.py','freeze.py','policy_lib.py']:
    shutil.copyfile(V/name,S/name)
shutil.copytree(V/'arena',S/'arena',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
shutil.copyfile(V.parent/'public-maps.json',R/'public-maps.json')
for f,name in [('self7/skills7.npz','skills.npz'),('graph7/gate.npz','gate.npz'),('graph7/values.npz','values.npz'),('orbit7/alignment.npz','alignment.npz'),('orbit7/mixture.py','mixture.py')]:
    shutil.copyfile(B/f,S/name)
save('manifest.txt',code(V/'manifest.txt').rstrip()+'\nmixture.py\nalignment.npz\n')
s=code(V/'submission.py')
s=replace(s,'        self.response.original = self.response.table','''        self.response.original = self.response.table
        self.response.align = tuple(map(tuple, obs["objects"])) in agent.aligned''')
s=replace(s,'        root = Path(artifact_dir)','''        root = Path(artifact_dir)
        with np.load(root / "alignment.npz", allow_pickle=False) as menus:
            self.aligned = {tuple(map(tuple, menus[key].tolist())) for key in menus.files}''')
save('submission.py',s)
s=code(V/'responder.py')
s=replace(s,'import reconnect','import reconnect\nimport mixture')
s=replace(s,'        alt.observe(z)','''        if getattr(self, "align", False):
            mixture.observe_alt(alt, z, Robust.observe, "align")
        else:
            alt.observe(z)''')
s=replace(s,'            proposal = narrow_route(self, z, remaining)','''            if getattr(self, "align", False):
                proposal = mixture.propose(self, z, remaining, "align")
            if proposal is None:
                proposal = narrow_route(self, z, remaining)''')
save('responder.py',s)
print('Selected controller layouts:',[i for i,p in json.loads((B/'orbit7/outcome.json').read_bytes()).items() if p['enabled']])

