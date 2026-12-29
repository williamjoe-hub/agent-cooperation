from pathlib import Path
import json,sys,numpy as np
def compare(mask):
 d={}
 for p in Path('cache').glob('*_'+mask+'.json'):
  q=p.with_name(p.stem.rsplit('_',2)[0]+'_0_base.json')
  if not q.exists():continue
  a,b=map(lambda x:json.loads(x.read_bytes()),(p,q))
  for ia,ib in zip(a,b):
   m,w,seed,i,j,feeder,c,l=ia
   left=bool(j%2)^bool(i)
   side=left if m==3 else feeder
   group='r' if w in {'balanced','patient','rush','fast','brisk','rushy','swift'}else 'bc'
   d.setdefault((m,group,side),[]).append((ib[6],c))
 for k,l in sorted(d.items()):
  a,b=np.array(l).T
  print(k,len(a),round(a.mean(),3),round(b.mean(),3),int((b-a).sum()),int((b>a).sum()),int((b<a).sum()))
 print(mask,'all',sum(y-x for l in d.values() for x,y in l))
for m in sys.argv[1:]:compare(m)

