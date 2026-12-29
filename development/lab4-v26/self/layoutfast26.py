from setup26 import *
import shutil
dest=WORK/'swift'
dest.mkdir(exist_ok=True)
for src in (WORK/'release26').iterdir():
    if src.is_file():shutil.copyfile(src,dest/src.name)
s=(WORK/'temper'/'cadence24.py').read_text()
code=(WORK/'solve26.py').read_text()
code=code[code.index('def levels'):code.index('def prepare_order')].rstrip()
code=code.replace('def solve_layout(states, edges, ptr, progress, cap=31):','def solve(states, edges, ptr, cap=31):\n    """Retain only exact finish times. Recover policy edges on the chosen path."""')
code=code.replace('def levels(','def _levels(').replace(' in levels(',' in _levels(')
code=code.replace('def fill(','def _fill(').replace('if fill(','if _fill(')
code=code.replace('group(rows, low, dst, flip, duration, block)', '_group(rows, low, dst, flip, duration)')
code=code.replace('group(rows, low, dst, arc[:, 4], arc[:, 3].astype(np.int16), n)', '_group(rows, low, dst, arc[:, 4], arc[:, 3].astype(np.int16))')
s=s[:s.index('def solve(states,')]+code+'\n\n\n'+s[s.index('class Layout:'):]
assert 'solve26' not in s and 'self.policy' not in s
(dest/'cadence24.py').write_bytes(s.encode())
print('compiled',len(s),dest)

