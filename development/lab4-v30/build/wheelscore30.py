from wheelgpu30 import *
from tidescore30 import samples
import argparse
from functools import lru_cache
@lru_cache(1)
def host():
    dll=c.CDLL(str(P/'wheelhost30.dll'))
    I=c.c_int;U=c.c_void_p
    for name,args,ret in [('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),
        ('build_routes',[U],I),('local30',[U,I,U,U,U,U,U,U],I),('replay30',[U,I]+[U]*5+[I,I,U],I)]:
        fn=getattr(dll,name);fn.argtypes=args;fn.restype=ret
    return dll
from wheelboard30 import board as layout
