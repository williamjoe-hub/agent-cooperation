from meta30 import *
folder=TOP/'lab4-v26/self'
for tag in ('aim4','four26','door0','door1','door2','pub3','pub4','pub5','pub6','pub7','pub8','pub9'):
 p=folder/(tag+'.json')
 if p.exists():
  a=json.loads(p.read_text())
  if not isinstance(a,dict):continue
  rows=[(v['min'],k)for k,v in a.items()if isinstance(v,dict)and v.get('min')]
  print(tag,len(a),sorted(rows)[:2])
