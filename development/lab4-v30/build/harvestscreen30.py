"""Paired prefix replay and endgame after first intervention, development partners only."""
from harvestgap30 import *
from harvestwindow30 import Window
from spot29 import bench25,locator
import spot29,peers28,duel27
bench25.file=locator;spot29.fallback=peers28.file
def act(f,z,k,tr,i,mode):
    first=315
    name=z['name'];seeds=z['seeds']
    seeds1=[int(t)+2-i for t in seeds];m=z['m']
    peer=bench25.Local(name,m,seeds1,1-i)
    assert sha(peer.src)==z['cfg']['peer']
    assert peer.kind!='rule'
    n=len(seeds)
    for rng in peer.rng:rng.bit_generator.advance(first)
    # Verify that reconstructing loose items is exact.
    x=[state(k,row[first],i) for row in tr]
    changed=np.zeros(n,bool);w=[Window(i,mode)for _ in range(n)]
    old=np.asarray(z['orders'])[i]
    final=tr[:,:first,10].sum(1)
    roll=0
    for tick in range(first,400):
        actions=[]
        for a,entry in enumerate(w):
            raw=tr[a,tick]
            u=int(raw[6])
            if raw[18]==0 and (changed[a] or raw[11]<=4):
                v=entry.timing(k,x[a],tick,u)
                if v!=u:changed[a]=True
                u=v
            actions.append(u)
        if np.any(changed):
            mate=peer.act_batch([decode(k,state0,tick)for state0 in x])
            roll+=1
        else:
            for rng in peer.rng:rng.bit_generator.advance(1)
            mate=tr[:,tick,7]
        for j in range(n):
            a,b=actions[j],int(mate[j])
            ref=tr[j,tick]
            if not changed[j]:
                if ref[11]<=4 and x[j]!=state(k,ref,i):
                    if tick>first:raise AssertionError((f,i,j,tick,x[j],state(k,ref,i)))
                if b!=ref[7]:
                    raise AssertionError(('mismatch stream',m,name,i,j,tick,b,int(ref[7])))
            y,s=step(k,x[j],*((b,a)if i else(a,b)))
            x[j]=y;final[j]+=s
    assert np.all(final[~changed]==old[~changed])
    return old,final,changed,np.array([q.start for q in w])
def run(a):
    budget(a.guard);t0=time.time();stats=defaultdict(list);saved={}
    root=HOME/'studies/finish'/a.tag
    include='-'.join(a.pool)+'_'+('_'.join(a.group))
    file=root/(include+'_'+a.name+'.npz')
    root.mkdir(exist_ok=True,parents=True)
    assert not file.exists()
    for pool in a.pool:
        layout=None
        for f,z,k,batch in trials(a.tag,pool,a.maps,a.group):
            if layout!=z['m']:
                budget(a.reserve);layout=z['m']
                for fn in (legs,service,compose,home):fn.cache_clear()
            for mode in a.mode:
                group=str(layout)if pool in ('chalk','rust','stove')else z['family']
                if z['group']in ('bc','rule','hand'):continue
                rec=np.stack([act(f,z,k,tr,i,mode)for i,tr in enumerate(batch)])
                key=pool+'+'+f.stem+'+'+str(mode)
                saved[key]=rec.astype('i2')
                stats[(mode,group,z['group'])].append(rec)
    merged=defaultdict(list)
    for (mode,label,group),rows in sorted(stats.items()):
        array=np.concatenate(rows,axis=2)
        merged[mode].append(array)
        old,new,changed,t=array.transpose(1,0,2)
        print(mode,label,group,new.size,'on',int(changed.sum()),'gain',int((new-old).sum()),'loss',int((new<old).sum()),'zero',int((new==0).sum()-(old==0).sum()),flush=True)
    for m,vals in sorted(merged.items()):
        a0=np.concatenate(vals,axis=2)
        old,new,changed,t=a0.transpose(1,0,2)
        d=new-old
        print('all',m,d.size,'on',int(changed.sum()),'gain',int(d.sum()),'roles',d.sum(1).tolist(),'loss',int((d<0).sum()),flush=True)
    np.savez_compressed(file,**saved);save(file.with_suffix('.json'),dict(settings=vars(a),digest=sha(file),
        code=memo([P/q for q in ('harvestscreen30.py','harvestwindow30.py','harvestgap30.py')])))
    print('time',round(time.time()-t0,2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('name');p.add_argument('pool',nargs='+')
    p.add_argument('--maps',nargs='+',type=int);p.add_argument('--group',nargs='+',default=['ppo','mid','pg','cold'])
    p.add_argument('--mode',nargs='+',type=int,default=[30,42,54])
    for k,v in dict(guard=2320,reserve=1640).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())

