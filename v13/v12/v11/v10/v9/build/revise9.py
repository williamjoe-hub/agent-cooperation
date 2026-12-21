"""Freeze a second candidate, leaving the first archive intact."""
from lab9 import *
import subprocess,shutil
OUT=R/'revised'
def main():
    old=freeze(R/'src')
    dest=OUT/'src'
    dest.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(R/'public-maps.json',OUT/'public-maps.json')
    with zipfile.ZipFile(R/'oj.zip')as z:
        names=set(z.namelist())
        z.extractall(dest)
    for name in ['freeze.py','verify.py','policy_lib.py']:shutil.copyfile(R/'src'/name,dest/name)
    check=dest/'verify.py'
    check.write_bytes(check.read_bytes().replace(b'MAPS = ("forced_coord",',b'MAPS = ("cramped_room", "known-multiroom", "forced_coord",'))
    shutil.copytree(R/'src/arena',dest/'arena',dirs_exist_ok=True)
    t=(dest/'responder.py').read_text(encoding='utf8')
    patch='''    def policy(self, z, remaining):
        action = self._react(z, remaining)
        g = self.generic
        if (len(self.k.pots) == 1 and not self.unseen and z[4][0] <= 20
                and g.n >= 12 and min(self.scores) >= .13*self.acc and g.wait <= 19):
            b = g.ctrl.act(decode(self.k, z, 400 - remaining), self.i)
            if b != action:
                self.last = g.last = b
                self.bridge.clear()
                g.plan.clear()
                g.solo.clear()
                self.reference.prev = None
                self.reference.plan.clear()
            return b
        return action

    def _react(self, z, remaining):'''
    assert t.count('    def policy(self, z, remaining):')==1
    t=t.replace('    def policy(self, z, remaining):',patch)
    kitchen=True
    if kitchen:
        names.add('cache9.py')
        shutil.copyfile(D/'more9/cache9.py',dest/'cache9.py')
        t=t.replace('import serve9','import serve9\nimport cache9')
        t=t.replace('        self.last = a\n        return a','''        a = alt.last = cache9.choose(self, z, remaining, a, True)
        self.last = a
        return a''')
    (dest/'responder.py').write_bytes(t.encode())
    (dest/'manifest.txt').write_bytes(('\n'.join(sorted(names))+'\n').encode())
    proc=subprocess.run([sys.executable,'-E','-B',str(dest/'freeze.py')],capture_output=True,text=True,check=True)
    (OUT/'manifest.txt').write_bytes(proc.stdout.encode())
    sig=freeze(dest)
    save(OUT/'release.json',dict(archive=sig,original=old,ids=[0,9] if kitchen else [0],script=sha(Path(__file__)),files={p:sha(dest/p) for p in sorted(names)}))
    print(sig,len(names))
if __name__=='__main__':main()
