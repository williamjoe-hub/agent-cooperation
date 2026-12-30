"""Shortlist rotation and gate variants by replaying observed development prefixes."""
from navcatalog30 import *
import argparse
from dynamics import step,encode
from waves26 import Coast,TIMES
from track25 import Track
from work13 import area
from paths27 import costs,skew
from connected26 import critical
def simulator():
    dll=c.CDLL(str(P/'nav30.dll'))
    I=c.c_int;U=c.c_void_p
    for name,args,ret in [('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),
            ('resumeRef29',[I]+[U]*6+[I],I),('forms29',[I]+[U]*4,U)]:
        f=getattr(dll,name);f.argtypes=args;f.restype=ret
    lantern(dll)
    return dll
def policy(name):
    key=name.rstrip('0123456789');n=int(name[len(key):])
    path=HOME/'nets'/key/f'net{n}.npz'
    if not path.exists():path=AC/key/f'net{n}.npz'
    with np.load(path,allow_pickle=False)as f:p=[f[k]for k in 'AaBbCc']
    if len(p[0])<1344:p[0]=np.pad(p[0],((0,1344-len(p[0])),(0,0)))
    assert p[0].shape==(1344,80)
    return tr.joined(p),sha(path)
