"""Assemble policy tables. The deployment format contains no teammate IDs."""
from pathlib import Path
import numpy as np,sys,hashlib,json
D=Path(__file__).resolve().parent
def pack(tag,*pairs):
    arrays={}
    source={}
    for pair in pairs:
        name,_,file=pair.partition('=')
        if not file:file=name
        for ext,suffix in (('.data',''),('.end','_finish')):
            path=D/(file+ext)
            if ext=='.end' and not path.exists():continue
            x=np.fromfile(path,'u8,u4,u4')
            assert len(x)>0 and x['f1'].max()<6 and np.all(x['f0'][1:]>x['f0'][:-1])
            arrays['k_'+name+suffix]=np.ascontiguousarray(x['f0'])
            arrays['a_'+name+suffix]=x['f1'].astype('u1')
            source[name+suffix]=[path.name,len(x),hashlib.sha256(path.read_bytes()).hexdigest()]
    path=D/(tag+'.npz')
    np.savez_compressed(path,**arrays)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    print(tag,digest,round(sum(x.nbytes for x in arrays.values())/1048576,2),round(path.stat().st_size/1048576,2))
    path.with_suffix('.json').write_text(json.dumps({'inputs':source,'sha256':digest},indent=1))
if __name__=='__main__':pack(*sys.argv[1:])
