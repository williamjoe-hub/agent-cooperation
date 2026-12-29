"""Make the training-only combination of our existing PPO engine and new imitation partners."""
from lab25 import *
import subprocess
D0=D/'act'
base=(D0/'partner.h').read_text().replace('using namespace std;','using namespace std;\n#include "mentors26.h"').replace('peers[q].sample(z,t,temps[j],1-i,rand25())','mixed26(q,z,t,temps[j],1-i,rand25())')
(D0/'partner26.h').write_text(base,encoding='utf8')
for tag in sys.argv[1:]:
    fn=D0/('school'+tag+'.cpp')
    fn.write_text((D0/(tag+'.cpp')).read_text().replace('"partner.h"','"partner26.h"'),encoding='utf8')
    subprocess.run(['g++','-std=c++17','-O3','-fno-strict-aliasing','-ffast-math','-march=haswell','-shared','-static',str(fn.relative_to(R)),'-o',str(fn.with_suffix('.dll').relative_to(R))],check=True)
    print(fn,flush=True)

