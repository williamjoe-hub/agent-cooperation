from setup26 import *
from old_public import read
import itertools
from collections import Counter
def alternatives():
    Q,A,R=read(5)
    ix={tuple(q):i for i,q in enumerate(Q.tolist())}
    groups={}
    for key in 'abcd':
        data=json.loads((WORK/f'm5{key}.json').read_text())
        w=[line.split()for line in (WORK/f'm5{key}.out').read_text().splitlines()]
        d=[int(row[3])for row in w]
        for i,states in data['refs']:
            good=[(t,j)for t,j in states if t>=14 and d[j]+t<=400]
            if not good:continue
            t,j=max(good)
            moves=bytes(A[i,:t])+bytes(ord(x)-48 for x in w[j][5])
            assert len(moves)==d[j]+t
            pose=tuple(v if next((divmod(c,6)[role]for c in moves if divmod(c,6)[role]!=4),4)==5 else -(v//4)for role,v in enumerate(Q[i].tolist()))
            eligible=tuple(ix[xy]for xy in itertools.product(*[(p,)if p>=0 else tuple(range(-4*p,-4*p+4))for p in pose]))
            arr=np.frombuffer(moves,np.uint8)
            edges=[int(np.flatnonzero(A[u,:len(moves)]!=arr)[0])for u in eligible]
            rank=min(edges),t,-len(moves)
            if not pose in groups or groups[pose][0]<rank:
                groups[pose]=(rank,eligible,i,key,t,j,moves)
        del data,w
    print(Counter((r[0],len(u))for r,u,*_ in groups.values()))
    for n in [1,3,6,10,12,14,16,20,24,30]:
        print(n,len({i for r,u,*_ in groups.values() if r[0]>=n for i in u}),sum(1 for r,u,*_ in groups.values()if r[0]>=n))
    return groups
if __name__=='__main__':alternatives()

