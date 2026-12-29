"""Offline ensemble construction. Reuse simulator and network encoders from V22."""
from pathlib import Path
import sys,subprocess,os,json
D=Path(__file__).resolve().parent
W=D.parents[1]; V=W/'lab4-v22'
sys.path.insert(0,str(V/'build'))
from input22 import makeboard,public,np
def export(versions,stem='fit'):
 pgrp=[[],[],[]]
 for v in versions:
  for f in sorted((W/f'lab4-v{v}'/'build').glob('*.npz')):
   m=f.with_suffix('.json')
   if not m.exists()or m.stat().st_size>50000:continue
   z=json.loads(m.read_bytes())
   if type(z)!=dict or 'nav'not in z.get('config',{}):continue
   c=z['config'];n=c['nav']
   if f.stem in ('ember','garnet','loft'):continue
   g=('pose','distance','direct').index(n)
   with np.load(f)as data:
    w=[data[f'w{i}']for i in range(6)]
   pgrp[g].append((f.stem,c,w))
 print('Experts',[[r[0]for r in z]for z in pgrp],flush=True)
 assert len(set(map(len,pgrp)))==1 and len(pgrp[0])<=6
 t=['1',makeboard(public()[9]),str(len(pgrp[0]))]
 for a in pgrp[:2]:
  for name,c,w in a:
   assert c['width'][0]<=96 and c['width'][1]<=64
   t.append(' '.join(map(str,[*c['width'],c['temperature'],c['noise']])))
   for x in w:t.append(' '.join(map(str,x.ravel().tolist())))
 (D/(stem+'.text')).write_text('\n'.join(t)+'\n')
 with (D/(stem+'.bin')).open('wb')as fp:
  for name,c,w in pgrp[2]:
   assert c['width']==[80,48]
   for x in w:x.astype('f').tofile(fp)
   np.array([c['temperature'],c['noise']],'f').tofile(fp)
 groups=[]
 for v,g in [(17,0),(18,0),(19,1),(19,2),(20,1),(20,2),(21,1),(21,2)]:
  f=W/('lab4-v'+str(v)+('-r'if v>=20 else''))/'build'/'validation'
  if g:f/=f'trial{g}'
  f/='rl9.npz'
  if f.exists():groups.append(f)
 with (D/(stem+'.pg')).open('wb')as fp:
  np.array([len(groups)],'i4').tofile(fp)
  for f in groups:
   with np.load(f)as z:
    for name in ('actor_0.kernel','actor_0.bias','actor_1.kernel','actor_1.bias','policy.kernel','policy.bias'):z[name].astype('f').tofile(fp)
 print('pg count',len(groups))
def generate():
 # Distance-based menu and pose-based menu choose different routes at walls.
 s=(V/'build/peer19.h').read_text(encoding='utf8')
 s=s.replace('int H1,H2;', 'int H1,H2; bool useDistance=false;')
 s=s.replace('int m=x<0?-1:firstStep[x][s];','int m=x<0?-1:useDistance?gcost[s][x].action:firstStep[x][s];')
 s=s.replace('x<0?0:reach[x][s]/12.f','x<0?0:useDistance?gcost[s][x].distance/120.f:reach[x][s]/12.f')
 s=s.replace('int a=-1,best=INF;', 'int a=-1,best=9999;')
 s=s.replace('mat[i]==x&&reach[ct[i]][s]<best','mat[i]==x&&(useDistance?gcost[s][ct[i]].distance:reach[ct[i]][s])<best')
 s=s.replace('best=reach[a][s];','best=useDistance?gcost[s][a].distance:reach[a][s];')
 s=s.replace('int nearest=-1,val=INF;', 'int nearest=-1,val=9999;')
 s=s.replace('if(reach[x][s]<val&&','if((useDistance?gcost[s][x].distance:reach[x][s])<val&&')
 s=s.replace('nearest=x,val=reach[x][s];','nearest=x,val=useDistance?gcost[s][x].distance:reach[x][s];')
 s=s.replace('float score=d+','float score=(useDistance?.1f*gcost[s][x].distance:d)+')
 (D/'peer24.h').write_text(s,encoding='utf8')
if __name__=='__main__':
 generate()
 export(['11','12','13','14','15-r','16'])

