from setup26 import *
import shutil,hashlib
dest=WORK/"release26"
dest.mkdir(exist_ok=True)
def put(name,data):
    path=dest/name
    if path.is_file():assert path.read_bytes()==data
    else:path.write_bytes(data)
    print(hashlib.sha256(data).hexdigest(),name)
def src(p):
    return (WORK/p).read_text(encoding='utf-8')
for f in ('cadence24.py','replan14.py','slope25.py','supply25.py'):put(f,(WORK/'balanced'/f).read_bytes())
put('shortcuts24.npz',(WORK/'public_plus'/'shortcuts24.npz').read_bytes())
s=src("sparse26.py").replace('from functools import lru_cache\nimport numpy as np\n','').replace('A layout chooses a few complementary storage sites rather than two copies of\none shortcut. For a one-way transfer, keep each end on its cheapest approach\n','A layout chooses complementary storage sites. For a one-way transfer,\nkeep each end on its cheapest approach\n')
put("sparse26.py",s.rstrip().encode()+b'\n')
s=src("cruise26.py")
s=src("anchor_header.py").rstrip()+'\n\n\n'+s[s.index('@lru_cache(16)'):]
s=s.replace("    plans = collection(k).copy()\n    plans.update(proposals(k))",'''    direct = choices(k)
    plans = collection(k, direct)
    plans.update(proposals(k, direct))''')
s=s.replace('c:sum','c: sum').replace('    def add(name','\n    def add(name').replace('    if multi:', '\n    if multi:')
s=s.replace('        if cost + sum(counts[c] for c, h in setting) > 64:', '''        if any(not counts[c] for c, _ in setting):
            return
        if cost + sum(counts[c] for c, h in setting) > 64:''')
s=s.replace('    maximum = 560000','    # Keep the total number of expanded states bounded on every board.\n    maximum = 560000')
s=s.replace('    if net.ready or net.failed:', '    # Absolute targets keep repeated calls by different cooks idempotent.\n    if net.ready or net.failed:')
s=s.replace('        offset = t - start', '        # Wait for both incumbent optimizations before allocating another graph.\n        offset = t - start')
put("anchor26.py",s.rstrip().encode()+b'\n')

