"""Score the divider policy at different stages of a successful hand-off protocol."""
from lab27 import *
import duel27,link27,train27
from track25 import Track
from dynamics import initial,step
from core import kitchen
from bench27 import path,game,tr,names
from arrival25 import Arrival,bank
from collections import defaultdict
def teams(st,m):
    return {k:v for k,v in names(st,m).items() if k in ('ppo','hand','mid','fresh','freshmid')}
link27.file=train27.file=duel27.source
link27.getfamilies=teams
OUT=D27/'gates'
T=(25,39,52,64,79,93,115,138)
def create(st,m):
    dest=OUT/f'relay_{m}_{st}.npz'
    if dest.exists():return
    r=link27.Roller(m,name=st)
    other=[];labels=[];who=[];sides=[]
    if st=='chalk':
        for g in ['bc','rule']:
            for label in names(st,m)[g]:
                arr=tr('base',m,label,st)
                other.extend(arr);labels.extend([g]*len(arr));who.extend([label]*len(arr));sides.extend([0]*(len(arr)//2)+[1]*(len(arr)//2))
    k=kitchen(initial(public()[m],1))
    features=[];a0=bank(S26/'fit25_arrival10.npz')
    for idx,ep in enumerate([*r.tr,*other]):
        i=int(r.ids[idx,0]if idx<len(r.tr)else sides[idx-len(r.tr)])
        w=Track();a=Arrival()
        z=(int(ep[0,i]),int(ep[0,1-i]),1,1,(23,)*len(k.pots),())
        left=z[i]//4%k.w<k.w//2
        rows=[];deviations=0;last_take=0;seen=False
        for t,row in enumerate(ep[:max(T)+1]):
            assert z[i]==row[0] and z[3-i]==row[3]
            w.observe(k,z,i,t);a.watch(k,z,i,t,w.last)
            if t in T:
                q=a.vote(k,z,i,t,m,a0);chef=w.stats[1 if left else 0];supply=w.stats[0 if left else 1]
                rows.append([t, int(left), min(w.bad),max(w.ll),w.strong(7),w.nochange,w.still,w.jams,w.dry,w.moved,len(z[-1]),*chef[:9],*supply[:9],*q])
            w.last=int(row[6]);z,_=step(k,z,int(row[6+i]),int(row[7-i]))
        features.append(rows)
    np.savez_compressed(dest,x=np.asarray(features,'f'),g=[*r.group,*labels],who=[*np.take(r.names,r.ids[:,1]),*who],y=r.base)
    print('prefix',m,st,len(features),flush=True)
def run(st,m,net,at,z):
    dest=OUT/f'relay_{m}_{st}_{net}_{at}_{z}.npz'
    if dest.exists():return
    r=link27.Roller(m,name=st)
    scores=[]
    for t in T:
        q=r.test(net,at,t,z);assert q[:,2].sum()<12
        scores.append(q[:,0])
    np.savez_compressed(dest,scores=[*scores,r.base],y=r.base,g=r.group,left=r.side,names=np.take(r.names,r.ids[:,1]))
    print(m,st,net,at,z,(np.array(scores)-r.base).sum(1).tolist(),flush=True)
def view(st='stove',m=2,net='pebble',at=2880,z=0):
    with np.load(OUT/f'relay_{m}_{st}.npz')as a:x=a['x'];g=a['g'];names=a['who']
    with np.load(OUT/f'relay_{m}_{st}_{net}_{at}_{z}.npz')as h:y=h['y'];s=h['scores']
    return x,g,names,y,s
if __name__=='__main__':
    guard(3780)
    for st in ('stove','chalk'):
        create(st,2)
        for n in sys.argv[1:]:
            name,at,z=n.split(':')
            run(st,2,name,int(at),int(z))

