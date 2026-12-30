"""Retain improved plans only. Each public opening and both execution orders are checked."""
from setup30 import *
from startcalc30 import collect
from dynamics import step
from coord import connect
import routes10,sync12
import argparse
def incumbent(k,books,start):
    original=(*map(int,start),1,1,(23,23),())
    plan=connect(k,original,books[0])
    for n,book in enumerate(books[1:]):
        if book:plan=(sync12 if n==1 else routes10).improve(k,original,plan,book)
    return plan
def tally(k,start,plan):
    z=(*map(int,start),1,1,(23,23),());counter=0;events=[]
    for j,(a,b)in enumerate(plan[:400]):
        z,r=step(k,z,int(a),int(b))
        counter+=r
        events.extend([j+1]*r)
    return counter,events[-1]if events else 0
def run(a):
    budget(a.guard)
    root=HOME/'duet';k,books=collect(3);bypos={};ref={}
    for tag in a.tags:
        file=root/f'{tag}.npz'
        info=read(file.with_suffix('.json'));assert info['sha']==sha(file)
        ref[tag]=info['sha']
        with np.load(file) as data:
            for key,path,score in zip(data['starts'].tolist(),data['steps'],data['scores']):
                n,t=tally(k,key,zipplan(path))
                assert n==score
                saved=bypos.get(tuple(key))
                if saved is None or saved[0]<(n,-t):bypos[tuple(key)]=((n,-t),path.copy())
    entries=[];before=[];after=[]
    for pos,((n,t),path)in sorted(bypos.items()):
        plan=incumbent(k,books,pos)
        base,end=tally(k,pos,plan)
        before.append(base);after.append(max(base,n))
        if n>base:entries.append((pos,path))
    print('openings',len(before),'changed',len(entries),'orders',sum(before),sum(after),'avg',np.mean(before),np.mean(after),flush=True)
    if not entries:return
    pos,steps=zip(*entries)
    data=Path(P/f'duet30_{a.name}.npz')
    dest=root/(a.name+'.manifest.json')
    if not data.exists():np.savez_compressed(data,coords=np.asarray(pos,'i2'),moves=np.asarray(steps,'u1'))
    with np.load(data)as z:assert np.array_equal(pos,z['coords'])and np.array_equal(steps,z['moves'])
    save(dest,dict(policies=ref,code=sha(__file__),packed=sha(data),before=before,after=after,kitchen=public()[3]['map_hash']))
def zipplan(path):return np.stack(divmod(path.astype('i'),6),axis=1).tolist()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('tags',nargs='+')
    p.add_argument('--guard',type=int,default=1730)
    run(p.parse_args())

