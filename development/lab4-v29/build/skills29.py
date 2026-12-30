"""Build anticipation options on top of the existing trained option policy. Training tools only."""
from pathlib import Path
root=Path(__file__).resolve().parent
def write(name,raw): (root/name).write_text(raw,encoding='utf8')
def source(name):return (root/name).read_text(encoding='utf8')
h=source('history29.hpp')
h=h.replace('NIN+128','NIN+224').replace('48,NA>','48,24>')
h=h.replace('assert(n==NX29);','n=extend29(z,i,t,x,h,n);assert(n==NX29);')
h=h.replace('    int features(const World&z',source('forecast29.inc')+'\n    int features(const World&z')
h=h.replace('bias+NA*used','bias+24*used')
h+=r'''
#define forkmemory Profile29
#define equivalent same29
#define resume25 replay29
#define Fn Net29
#define NIN NX29
#define NA 24
#include "resume25.h"
'''
write('eager29.hpp',h)
p=source('assist29.py')
p=p.replace('width(m)+128','width(m)+224').replace("'room29.dll' if m==9 else 'snap29.dll'", "'eagerroom29.dll' if m==9 else 'eagerhall29.dll'")
p=p.replace("BUILD/'history29.hpp'","BUILD/'eager29.hpp',BUILD/'skills29.py',BUILD/'forecast29.inc'")
p=p.replace('    assert w[0].shape==(n,80)', '''    if w[5].size==19:
        choice=np.array([*range(18),3,4,0,2,10,11,18])
        w[4]=w[4][:,choice].copy()
        w[4][:,18:24]*=.56
        w[5]=w[5][choice].copy()
        w[5][18:24]=np.array([-1.55,-1.55,-1.42,-1.42,-1.75,-1.75])
    assert w[0].shape==(n,80) and w[4].shape==(48,25)''')
p=p.replace("anchor=get_net(pretrained(m),m);frozen=tr.joined(anchor)","anchor=get_net(pretrained(m),m);anchor[5][18:24]=-120;frozen=tr.joined(anchor)")
p=p.replace('hbuf=np.empty((400*n,18)','hbuf=np.empty((400*n,24)').replace('np.zeros((len(ids),19)','np.zeros((len(ids),25)').replace('dz[:,:18]','dz[:,:24]')
p=p.replace('if j==0:adjust[:-128]*=cfg.adapt','if j==0:adjust[:-224]*=cfg.adapt')
p=p.replace('collect(step,True)','collect(step,True)')
write('anticipate29.py',p)
p=source('rank29.py')
p=p.replace('from assist29 import','from anticipate29 import').replace('simroom29','eagerroom29').replace('simsnap29','eagerhall29').replace("WORK/'studies'/'screen'","WORK/'studies'/'advance'")
write('advance29.py',p)
p=source('parity29.py').replace('from assist29 import','from anticipate29 import').replace('from history29 import','from onward29 import').replace('h=np.zeros(18,','h=np.zeros(24,').replace("BUILD/'history29.py'","BUILD/'onward29.py'")
write('verify29.py',p)

