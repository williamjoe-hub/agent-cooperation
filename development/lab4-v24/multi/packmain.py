"""Deterministic inference source assembly."""
from pathlib import Path
D=Path(__file__).resolve().parent
src=(D/'delivery24.py').read_text(encoding='utf8').split('class Gap:')[0]
route=(D/'pass24.py').read_text(encoding='utf8').split('class Route:')[1].split('def choose(')[0]
route=route.replace('def step(self,k,z,i,r,m):','def resolve(self,k,z,i,r):')
route=route.replace('(14 if m in (1,2,5,6,8) else 52)','14')
route=route.split('                pool=')[0]+'''                pool=(59,58,41,39)
                c=next'''+route.split('                c=next')[1]
src+='class Gap:'+route
s=(D/'routing24.py').read_text(encoding='utf8')
s=s.replace("return 'near' if b>a else 'pose'","return 'pose'")
src+=s
(D/'passage24.py').write_text(src,encoding='utf8')

