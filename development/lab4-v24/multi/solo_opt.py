"""Reference solo upper bound using event-time Dijkstra on a public board."""
from functools import lru_cache
from heapq import heappop,heappush
from pathlib import Path
import json,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'base'))
from dynamics import initial
from core import kitchen
from robust import journeys
k=kitchen(initial(json.loads((D.parent/'public-maps.json').read_bytes())[9],4))
@lru_cache(None)
def event(p,target,source):
 return tuple((len(path),pose) for pose,path in journeys(k,p,-1).get(target,()) if not source or pose//4==source)
def nexts(state):
 s,h,pots,shelf=state
 need=max(pots)>20;busy=min(pots)<=20
 work=[]
 if h==1:
  if need:work.append((9,0,3,pots,shelf,0,0))
  if busy:work.append((k.plates[0],0,5,pots,shelf,0,0))
  if need:
   for j,c in enumerate((12,21,30,39)):
    if (shelf>>j)&1:work.append((c,c+1,3,pots,shelf^(1<<j),0,0))
 elif h==3:
  for j,c in enumerate((12,21,30,39)):
   if not (shelf>>j)&1:work.append((c,c-1,1,pots,shelf|(1<<j),0,0))
  for j,c in enumerate(k.pots):
   if pots[j]>20:
    work.append((c,0,1,pots,shelf,0,0))
 elif h==5:
  for j,c in enumerate(k.pots):
   if pots[j]<=20:work.append((c,0,9,pots,shelf,pots[j]+1,0))
 elif h==9:work.append((17,0,1,pots,shelf,0,1))
 for goal,face,carry,ts,stock,wait,reward in work:
  for cost,pos in event(s,goal,face):
   duration=max(wait,cost)
   p=[u if u>20 else max(0,u-duration)for u in ts]
   if goal in k.pots:
    j=k.pots.index(goal);p[j]=max(0,p[j]-1)if h==3 and p[j]!=21 else 19 if h==3 else 23
   yield duration,(pos,carry,tuple(p),stock),reward,goal
def solve(limit):
 origin=(10*4+3,1,(23,23),0)
 visited={};weights={(origin,0):0}
 queue=[(0,origin,0,None)]
 goal=0
 while queue:
  time,z,orders,parent=heappop(queue)
  if (z,orders)in visited:continue
  visited[z,orders]=(time,parent)
  if orders>goal:
   goal=orders;print(orders,time,len(visited),flush=True)
   if orders>=limit:
    rev=[]
    while parent is not None:
     z,n,a=parent
     stamp,parent=visited[z,n];rev.append((stamp,a))
    print(list(reversed(rev)))
    return
  for dt,y,r,a in nexts(z):
   key=y,orders+r
   value=time+dt
   if weights.get(key,10**9)>value:
    weights[key]=value
    heappush(queue,(value,y,orders+r,(z,orders,a)))
if __name__=='__main__':solve(5)

