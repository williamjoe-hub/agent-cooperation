"""Unit tests of the finite-horizon kernels against direct game transitions and NumPy."""
from wharffit30 import *
from dynamics import step
def verify(m,mode,side,second):
    boxes=[7,12,17]
    board=Map(m,mode,boxes,None,side)
    k=tr.kitchen(tr.initial(public()[m],4321))
    assert list(k.pots)==board.pots
    peers=roster(m,'quick')
    rng=np.random.default_rng(31043+m)
    solver=Train(board,argparse.Namespace(risk=0.,jam=0.,wait=0.,block=0.,second=second))
    solver.estimates(peers)
    N=board.length
    n=1376
    sel=rng.integers(0,N,n)
    probs=solver.prob.get(np.empty(N,'uint64'))[sel]
    prob=np.diff(np.c_[np.zeros(n),((probs[:,None]>>np.arange(0,60,12,dtype='uint64'))&4095).astype(float)/4095,np.ones(n)])
    js=sel//board.nt
    pair=js//16;hands=js%16
    sj=pair//board.nv;qj=pair%board.nv
    positive=np.zeros((n,6))
    for x,name in enumerate(peers):
        u,v,z,A,a,B,b=board.net(name,x)
        X=np.tanh(u[sj,hands>>2]+v[qj,hands%4]+z[sel%board.nt])
        Y=np.tanh(X@A.reshape(96,96)+a)
        Z=Y@B[:,:6]+b
        Z=np.exp(Z-Z.max(axis=1,keepdims=True));positive+=Z/Z.sum(axis=1,keepdims=True)
    err=np.max(np.abs(positive/len(peers)-prob))
    assert err<=.000251,err
    v0=rng.random(N,dtype='f')
    solver.a.set(v0)
    solver.step(True,toss=-1.)
    data=solver.a.get(np.empty_like(v0))[sel]
    pick=solver.out.get(np.empty(N,dtype='u1'))[sel]&7
    num_tested=0;maxgap=0
    for j in range(n):
        s=board.poses[sj[j]];q=board.other[qj[j]]
        if s//4==q//4:continue
        h=(1,3,5,9)[hands[j]>>2];u=(1,3,5,9)[hands[j]%4]
        pots=tuple(int(r)for r in board.timers[sel[j]%board.nt])
        items=tuple((c,(1,3,5)[v])for j0,c in enumerate(boxes)if (v:=sel[j]%board.nt//board.pt//(3**j0)%3))
        z=q,s,u,h,pots,items
        assert board.key(s,q,h,u,pots,items)==sel[j]
        here=s//4+board.off[s%4];there=q//4+board.off[q%4]
        if m==9 and board.pots[0]in (here,there):continue
        if (here in boxes and h==9)or (there in boxes and u==9):continue
        if here==there and here in k.counters and here not in boxes:continue
        rates=np.zeros(6)
        for a in range(6):
            ok=a!=5
            for b in range(6):
                c=4 if b==5 and u==9 and q//4+board.off[q%4]in k.counters else b
                if second:y,r=step(k,z,c,a)
                else:
                    rev=(s,q,h,u,pots,items)
                    v,r=step(k,rev,a,c)
                    y=(v[1],v[0],v[3],v[2],v[4],v[5])
                if a==5 and h!=y[3] and (here not in k.counters or here in boxes):ok=True
                idx=board.key(y[1],y[0],y[3],y[2],y[4],y[5])
                rates[a]+=prob[j,b]*(r+.997*float(v0[idx]))
            if a<4 and board.si[s]==board.si[step(k,z,4,a)[0][1]]:rates[a]-=.0001
            if a==5:
                if here in k.counters and here not in boxes or not ok:rates[a]=-10.
                else:rates[a]+=.0001
        gap=abs(np.max(rates)-data[j])
        if gap>.000003 or rates[pick[j]]+3e-6<np.max(rates):
            raise AssertionError((j,z,rates,pick[j],data[j],gap))
        maxgap=max(maxgap,gap);num_tested+=1
    solver.close()
    print('OK',m,mode,num_tested,'states, max errors',err,maxgap,flush=True)
if __name__=='__main__':
    ctx=gpu.init()
    for case in sys.argv[1:]:
        budget(3170);verify(*map(int,case.split(':')))
