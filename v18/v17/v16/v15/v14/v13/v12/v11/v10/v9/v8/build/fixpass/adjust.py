from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
def install(mode,corridor,passage8,old,plan):
    if mode=='compact':
        s=spec_from_file_location("newpassage",Path(__file__).resolve().with_name("passage8.py"))
        v=module_from_spec(s);s.loader.exec_module(v)
        passage8.propose=v.propose
        corridor.difficult=v.difficult
    elif mode=='stalled':
        corridor.guard=lambda a,z,b:old(a,z,b) if a.generic.wait>=5 else b
        passage8.propose=lambda a,z,r:plan(a,z,r) if a.generic.wait>=5 else None
    elif mode=='stuckguard':
        corridor.guard=lambda a,z,b:old(a,z,b) if a.generic.wait>=5 else b
    else:raise ValueError(mode)
