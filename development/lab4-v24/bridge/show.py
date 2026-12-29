import sys,json,gzip
from pathlib import Path
m,p,i,j=sys.argv[1:5]
i=int(i);j=int(j)
raw=json.load(gzip.open(next(Path('cache').glob(f'{m}-{p}-*.json.gz')),'rt'))
record=raw['traces'][raw['n']*i+j]
def show(x):
 def pose(s):return str(s//4)+('^','v','>','<')[s%4]
 def hand(a):return {1:'.',3:'o',5:'d',9:'S'}[a]
 for t,z in enumerate(x[:-1]):
  if not (int(sys.argv[6])<=t<int(sys.argv[7])):continue
  q=x[t+1];a=z[6+i];b=z[7-i]
  if 'all'not in sys.argv and z[2:4]==q[2:4] and t%12:continue
  print('%3d'%t,pose(z[i])+hand(z[i+2]),pose(z[1-i])+hand(z[3-i]),list(z[4]),' '.join(str(s)+hand(h)for s,h in z[5]),'^v><.X'[a]+'^v><.X'[b],round(z[9][-1],2) if len(z)>9 else '')
if sys.argv[5]=='old':show(record)
else:
 rs=json.load(gzip.open(f'trace-{sys.argv[5]}-{p}.json.gz','rt'))
 show(rs[raw['n']*i+j]['trace'])
