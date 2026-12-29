from b26 import *
import subprocess
if __name__=='__main__':
    guard(4200)
    src=(W/'act/tray26.cpp').read_text()
    partner=(W/'act/bc26.cpp').read_text()
    src=src[:src.index('    int partner(')]+partner[partner.index('    int partner('):]
    src=src.replace('#include "story26.h"', '#include "partner.h"\n'+next(line for line in partner.splitlines()if line.startswith('extern "C"')))
    (W/'act/thyme26.cpp').write_text(src)
    p=dict(np.load(W/'act/basil/net1100.npz'))
    p['A']=np.pad(p['A'],((0,80),(0,0)))
    np.savez_compressed(W/'act/pad_basil.npz',**p)
    args=['g++','-std=c++17','-O3','-ffast-math','-fno-strict-aliasing','-march=haswell','-static','-shared','act/thyme26.cpp','act/legacy26.cpp','-o','act/thyme26.dll']
    subprocess.run(args,check=True)
