"""Memoize pure search subproblems without changing score, beam, ordering or model."""
from lab17 import *
import shutil,subprocess
def replace_once(x,src,dst):
    assert x.count(src)==1,src
    return x.replace(src,dst)
def make():
    root=R/'fast'
    S=root/'src'
    (root/'logs').mkdir(parents=True,exist_ok=True)
    shutil.copytree(R/'src',S,dirs_exist_ok=True)
    shutil.copyfile(R/'public-maps.json',root/'public-maps.json')
    for name in ('robust','cross','dynamics'):
        p=S/(name+'.py')
        x=p.read_text(encoding='utf8')
        if name=='dynamics':
            x=replace_once(x,'import random',"""import random
from functools import lru_cache

@lru_cache(1024)
def advance17(timers):
    return tuple(p - 1 if 0 < p <= 20 else p for p in timers)
""")
            x=replace_once(x,'    pots = tuple(p - 1 if 0 < p <= 20 else p for p in pots)','    pots = advance17(pots)')
        else:
            x=replace_once(x,'    @staticmethod\n    def walk(k, i, style, stage, state, g, limit):',
                '    @staticmethod\n    @lru_cache(24576)\n    def walk(k, i, style, stage, state, g, limit):')
            if name=='cross':
                x=replace_once(x,'    def goals(self, state):\n        k, i = self.k, self.role',"""    def goals(self, state):
        return self.options17(self.k, self.role, self.stage, state)

    @staticmethod
    @lru_cache(32768)
    def options17(k, i, stage, state):""")
                x=replace_once(x,'elif self.stage and not k.bridge and len(items) < 2:', 'elif stage and not k.bridge and len(items) < 2:')
        p.write_bytes(x.encode())
    subprocess.run([sys.executable,'-E','-B',str(S/'freeze.py')],capture_output=True,check=True)
    sig=freeze(S)
    save(R/'logs/speed.json',dict(base=freeze(R/'src'),archive=sig,script=sha(Path(__file__)),files={n:sha(S/n) for n in ('cross.py','robust.py','dynamics.py')}))
    print(sig,flush=True)
if __name__=='__main__':make()
