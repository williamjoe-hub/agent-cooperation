"""Check transformed dynamics and frozen learner logits including action indices."""
from spraymaps30 import *
from dynamics import step
def logit(k,z,w,t):
    s,q,u,v,pots,items=z
    a=w[:81*26*96].reshape(81,26,96)
    b=w[81*26*96:]
    h=b[:96].copy()
    for r,(p,carry) in enumerate(((q,v),(s,u))):
        row=a[p//4];h+=row[r]+row[2+r*4+p%4]
        if carry==3:h+=row[23]
        if carry==5:h+=row[22]
        if carry==9:h+=row[18]*3+row[21]
    for c,d in zip(k.pots,pots):
        if d>=20:h+=a[c,16]*(23-d)
        else:h+=3*a[c,18]+a[c,20]*d+(a[c,21]if d==0 else 0)
    for c,carry in items:h+=-a[c,11]+(3*a[c,18]+a[c,21]if carry==9 else a[c,23 if carry==3 else 22])
    if t>360:h+=a[0,25]
    return np.tanh(np.tanh(h)@b[96:96+9216].reshape(96,96)+b[96+9216:192+9216])@b[-582:-6].reshape(96,6)+b[-6:]
def test(m):
    spec=atlas.nc.terrain(m);k,board,geo=layout(spec)
    w=encode_net(extra.peers(m)[-1],board)
    rng=np.random.default_rng(4378+m);allpos=seats(k)
    worst=0.
    for r in range(8):
        s,order,dir=relabel(spec,r);rev=order.argsort();turn=dir.argsort()
        other,b,g=layout(s)
        peer=peer_transform(w,order,dir)
        assert np.array_equal(b,board[order])
        def orient(z):
            def shift(p):return 4*int(rev[p//4])+int(turn[p%4])
            u,v,x,y,pots,items=z
            ps=tuple(pots[k.pots.index(order[c])]for c in other.pots)
            return shift(u),shift(v),x,y,ps,tuple(sorted((int(rev[c]),value)for c,value in items))
        for j in range(100):
            a,b=map(int,allpos[rng.integers(len(allpos))]+rng.integers(0,4,2))
            z=(a,b,*map(int,rng.choice([1,3,5,9],size=2)),tuple(map(int,rng.integers(0,24,2))),
              tuple(sorted((int(v),int(rng.choice([3,5,9]))) for v in rng.choice(k.counters,2,replace=False))))
            vz=orient(z)
            t=int(rng.integers(0,400))
            worst=max(worst,float(np.max(abs(logit(k,z,w,t)[dir]-logit(other,vz,peer,t)))))
            u,v=map(int,rng.integers(0,6,2))
            nxt,cnt=step(k,z,u,v)
            assert (orient(nxt),cnt)==step(other,vz,int(turn[u]),int(turn[v]))
    print(m,'positions',800,'maximum logit error',worst,flush=True)
    assert worst<.0001
if __name__=='__main__':
    for fam in (4,2,0,1):test(extra.rows('train',(fam,))[0]['m'])

