"""Build a compact inference table, keeping exactly the stored integer moves."""
from pathlib import Path
import numpy as np,sys,json,hashlib
D=Path(__file__).resolve().parent
def save(tag,labels):
 out={}
 stats={}
 for line in labels:
  name,_,file=line.partition('=')
  src=D/((file or name)+'.data')
  a=np.fromfile(src,'u8,u4,u4')
  assert np.all(a['f0'][1:]>a['f0'][:-1]) and np.max(a['f1'])<6
  out['k_'+name]=np.ascontiguousarray(a['f0'])
  out['a_'+name]=a['f1'].astype('u1')
  stats[name]=[src.name,len(a),hashlib.sha256(src.read_bytes()).hexdigest()]
 output=D/(tag+'.npz')
 np.savez(output,**out)
 sig=hashlib.sha256(output.read_bytes()).hexdigest()
 (D/(tag+'.json')).write_text(json.dumps(dict(files=stats,sha256=sig),indent=1))
 print(output.name,output.stat().st_size,sig)
if __name__=='__main__':save(sys.argv[1],sys.argv[2:])

