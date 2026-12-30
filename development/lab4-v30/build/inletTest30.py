from pathlib import Path
import hashlib
def install(submission,args):
    original=submission.load_library
    art=Path(__file__).parent/'opens30'/(args[0]+'.npz')
    if len(args)>1:assert hashlib.sha256(art.read_bytes()).hexdigest()==args[1]
    def gate(p,*a,**kw):
        if Path(p).name=='anchors29.npz':p=art
        return original(p,*a,**kw)
    submission.load_library=gate
