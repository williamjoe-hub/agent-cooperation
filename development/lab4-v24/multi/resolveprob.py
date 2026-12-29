"""Study occupancy-release response in an older training cohort."""
from doorprob import *
import doorprob as d
import collections,json
for g,i,n in [(19,1,5),(19,1,1),(20,0,2),(21,1,2)]:
 row=json.load(open(f'cache/9-{g}_0-8321573-6-2-{i}.json'))[n]
 d.P=m.partner(f'{g}_0',[1],1)
 x=row[215]
 s,q,h,v,ps,items=x[i],x[1-i],x[i+2],x[3-i],tuple(x[4]),tuple(tuple(s)for s in x[5])
 print(g,i,n,'stalled',s//4,q//4,q%4,h,v,ps,items,collections.Counter(x[7-i]for x in row[130:]))
 for hand,stock in ([(h,items),(1,items+((26,9),))] if h==9 else [(h,items)]):
  best=[];scores=[]
  for p in k.floor:
   if g==21 and p not in (13,22):continue
   if p==q//4:continue
   for a in range(4):
    if a!=s%4 and ((p-(-9,9,1,-1)[a] not in k.floor and p+(-9,9,1,-1)[a] in k.floor)):continue
    u=dist((4*p+a,q,hand,v,ps,stock),215)
    pr=sum(u[b] for b,t in enumerate(k.moves[q][:4]) if t//4 not in (p,q//4))
    best.append((float(pr),p,a))
  print(hand,' '.join('%.5f=%d-%d'%q for q in sorted(best,reverse=True)[:6]))
