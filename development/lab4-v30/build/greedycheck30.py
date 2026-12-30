from greedyfit30 import *
from cross import intend
import argparse
def test(m,boxes):
    board=Map(m,1,boxes)
    t=Train(board,argparse.Namespace(style=0))
    k=tr.kitchen(tr.initial(public()[m],37))
    rng=np.random.default_rng(418416+m)
    test=min(board.length,1200000)
    sample=rng.choice(test,size=3000)
    for style in range(3):
        t.risk.style=style
        entries=rng.choice(board.length,4000)
        t.estimates([])
        probs=t.prob.get(np.empty(board.length,'uint64'))[entries]
        dist=np.diff(np.c_[np.zeros(len(entries)),((probs[:,None]>>np.arange(0,60,12,dtype='uint64'))&4095).astype(float)/4095,np.ones(len(entries))])
        err=0.
        for r,key in enumerate(entries):
            row=key//board.nt;pair=row//16
            s=board.poses[pair//board.nv];q=board.other[pair%board.nv]
            if s//4==q//4:continue
            h=(1,3,5,9)[row//4%4];v=(1,3,5,9)[row%4]
            ts=tuple(board.timers[key%board.nt])
            items=tuple(sorted((c,3)for j,c in enumerate(boxes)if key%board.nt//board.pt&(1<<j)))
            a=intend(k,q,v,h,ts,items,style)
            p=(.05,.035,.025)[style]
            if a<0:a=4;p+=.15*(1-p)
            if a<4 and k.moves[q][a]//4==s//4:a=4;p+=(.1 if style==2 else .25)*(1-p)
            expected=np.zeros(6);expected[:5]=p*.2;expected[a]+=1-p
            diff=np.max(abs(dist[r]-expected));err=max(err,diff)
            assert diff<.000251,(s,q,h,v,ts,items,dist[r],expected)
        print(m,len(boxes),style,round(err,7))
    t.close()
if __name__=='__main__':
    ctx=gpu.init();test(1,[]);test(4,[20]);test(7,[])
