"""Serial release packaging with a configurable system-commit guard."""
from make30 import *
import argparse
arg=argparse.ArgumentParser();arg.add_argument('tag');arg.add_argument('--guard',type=int,default=2740)
cfg=arg.parse_args()
guard(cfg.guard)
tag=cfg.tag
print('begin',tag,flush=True)
assert folder(tag)==HOME/'variants'/tag or tag=='reef30'
NewBundle(folder(tag).name,POLICY[tag]).package()
ref=confirm(tag)
print(tag,ref['archive'],ref['size'],ref['count'],ref['unpacked'],flush=True)

