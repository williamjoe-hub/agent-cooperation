from envelope import *
def frontier():
    k=env(7)
    known=upper(schedules())
    unknown=[(u,v)for u in k.moves for v in k.moves if u//4!=v//4 and (u,v)not in known]
    for a,b in itertools.product((79,187),repeat=2):
        da,db=coord.distance(k,a),coord.distance(k,b)
        pairs=collections.Counter((da[s],db[t])for s,t in unknown)
        front=[(i,j)for i,j in pairs if not any(l<=i and r<=j and (l,r)!=(i,j)for l,r in pairs)]
        print(a,b,[(x,pairs[x])for x in sorted(front)])
        yield from ((a,b,i,j)for i,j in front)
if __name__=='__main__':list(frontier())
