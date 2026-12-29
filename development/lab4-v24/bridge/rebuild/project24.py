"""Expand partner probabilities across the private storage state."""
import numpy as np,sys
from pathlib import Path
def project(g,side):
    prefix=f"b{g}{side}0"
    with open(prefix+".codes","rb")as f:
        x,y=np.fromfile(f,"i4",count=2)
        a,b=np.fromfile(f,"i4").reshape(2,512,10)
    with open(f"c0{side}0.codes","rb")as f:
        u,v=np.fromfile(f,"i4",count=2)
        c,d=np.fromfile(f,"i4").reshape(2,512,10)
    # The stash is only reachable by our side. The approximate prior ignores
    # the staged item. It is included in all dynamics and legal action checks.
    assert y==v and np.array_equal(b,d)
    from collections import Counter
    maps=[Counter()for _ in range(u)]
    board=['WWWWWWWWW','O WXWOW X','W   P   W','W   P   W','WWWBWBWWW']
    for row,grid in enumerate(board):
        for col,obj in enumerate(grid):
            if obj!=' 'or (col<4)!=(side==0):continue
            for h in (1,3,5,9):
                for face in range(4):
                    z=(row*9+col)*4+face
                    maps[c[z,h]][a[z,h]]+=1
    idx=[counts.most_common(1)[0][0] for counts in maps]
    source=np.memmap(prefix+'.prob','f4',mode='r',shape=(x,y,576,6))
    with open(f"c{g}{side}0.prior","wb")as f:
        for n in range(3):
            for x in idx:source[x].tofile(f)
if __name__=="__main__":project(int(sys.argv[1]),int(sys.argv[2]))
