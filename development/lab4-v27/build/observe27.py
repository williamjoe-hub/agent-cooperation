"""Only extract features that are visible in the online episode, with no preassigned partner label."""
from bench27 import *
from train27 import kitchen,initial
from dynamics import step
from track25 import Track
from signal26 import TICKS, Signal, vector
from arrival25 import Arrival,bank,predict
from fork27 import getfamilies
OUT=D27/'gates'
OUT.mkdir(exist_ok=True)
def cons(m,study='chalk',tag='base'):
    g=getfamilies(study,m)
    g['bc']=names(study,m)['bc']
    g['rule']=names(study,m)['rule']
    target=OUT/f'prefix_{m}_{study}.npz'
    if target.exists():return
    k=kitchen(initial(public()[m],71))
    votes=bank(S26/'fit25_arrival10.npz')
    cls=bank(S26/'fit25_switch.npz')
    net=S26/f'fit25_grid{m}.npz'
    labels=[];dat=[];peers=[];meta=[];ref=[]
    for name,actors in g.items():
        for u in actors:
            p=path(tag,m,u,study)
            if not p.with_suffix('.npz').exists():continue
            games=tr(tag,m,u,study)
            ref.append(sha(p.with_suffix('.npz')))
            for j,ep in enumerate(games):
                i=int(j>=len(games)//2)
                w=Track();a=Arrival();s=Signal()
                z=(int(ep[0,i]),int(ep[0,1-i]),1,1,(23,)*len(k.pots),())
                labels.append(name);peers.append(u)
                take=[];info=[]
                ready=True
                for t,row in enumerate(ep[:83]):
                    assert z[i]==row[0]and z[3-i]==row[3]
                    w.observe(k,z,i,t);a.watch(k,z,i,t,w.last)
                    s.watch(k,z,i,t,w,S26/'coast26_moves.npz',net)
                    if t in TICKS:
                        prior=a.vote(k,z,i,t,m,votes)
                        v=vector(s,m,t,w,prior)
                        take.append(v)
                        info.append([t,min(w.bad),w.strong(6),ready,w.dry,w.still,w.nochange,w.moved,w.fetched,w.fed,w.ready,w.sold,w.jams,max(w.ll),w.pause,w.blocked,w.stats[1][9],w.stats[1][5],z[i]//4,z[1-i]//4,z[i+2],z[3-i]])
                    ready=bool(row[18])
                    w.last=int(row[6]);z,_=step(k,z,int(row[6+i]),int(row[7-i]))
                dat.append(take);meta.append(info)
    x=np.asarray(dat,'f')
    q=predict(x.reshape(-1,x.shape[-1]),cls).reshape(len(dat),len(TICKS),5)
    np.savez_compressed(target,x=x,q=q,f=np.asarray(meta,'f'),peer=peers,g=labels,ref=ref)
    print(m,len(x),x.shape,flush=True)

def openfile(m,study='chalk'):
    with np.load(OUT/f'prefix_{m}_{study}.npz',allow_pickle=False)as v:return dict(v)
if __name__=='__main__':
    guard(4530)
    for m in map(int,sys.argv[1:]):cons(m)

