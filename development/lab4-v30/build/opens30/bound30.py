from check30 import *
for m in (7,5,6):
 k,_=spec(m)
 known=covered(m,('shortcuts24',HERE/'anchors30.npz'))
 grid=collections.defaultdict(collections.Counter)
 for u,v in itertools.permutations(k.moves,2):
  if u//4==v//4:continue
  pair=tuple(sorted((k.dist[k.onions[0]][u],k.dist[k.onions[0]][v])))
  b1,b2=[k.dist[k.plates[0]][p]for p in (u,v)]
  grid[pair[0]][int((u,v)in known)]+=1
 print(m,[(i,d.get(1,0),sum(d.values())) for i,d in sorted(grid.items())])
