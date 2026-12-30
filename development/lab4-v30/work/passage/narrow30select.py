"""Rank compact state-conditioned changes on paired local simulations.
Only local training results determine actions. Developer games screen complete books.
"""
from narrow30fit import *
from narrows29Policy import select,weight,unpack_key,evaluate,parse

OPTIONS={
 'firm':'0,1.5,0.009,6,30,296,8',
 'soft':'0,0.9,0.004,6,30,296,6',
 'both':'0,1.1,0.006,14,30,296,6',
 'side':'1,1.0,0.004,38,30,296,6',
 'gap':'0,1.4,0.004,6,30,296,21',
 'empty':'0,0.8,0.005,262,30,296,5',
 'food':'0,0.8,0.005,518,30,296,5',
 'wait':'0,0.65,0.002,128,30,296,4',
 'move':'0,1.2,0.006,70,30,296,5',
 'time':'5,1.10,0.007,6,30,296,7',
 'end':'4,1.1,0.007,6,30,296,6',
 'start':'0,0.9,0.008,6,30,129,6',
 'steady':'0,1.3,0.007,6,129,296,6',
}
def readfull(tag):
    desc=read(HOME/(tag+'.json'))
    assert desc['phase']=='done',desc['through']
    src=HOME/(tag+'.npz')
    assert sha(src)==desc['archive']
    with np.load(src)as f:return f['keys'],f['stats'],f['samples']

def consensus(raw,version,z,p,mask):
    keys,x,samples=raw
    n,pairs=x.shape[:2];ix=np.arange(n);base=(keys>>34).astype('i')-1
    v=weight(x,version);d=v-v[ix,:,base][:,:,None]
    valid=(x[:,:,:,9]>0).all(axis=1)
    mean=d.mean(1);se=d.std(1)/math.sqrt(max(1,pairs-1))
    wins=(d>.002).sum(1);loss=(d<-.002).sum(1)
    profile=np.array([int(n[3:].split('-')[0]) for n in read(HOME/'full.json')['roster']])
    who=profile[x[ix,:,base,10].astype('i')]
    supporters=np.stack([(d*(who[:,:,None]==j)).sum(1)for j in (118,119,120,121,131,132,133,134)])
    ok=valid&(mean>0)&(wins>loss)
    if mask&1:ok&=((supporters>.005).sum(0)>(supporters<-.005).sum(0))
    if mask&2:ok&=((supporters>.005).sum(0)>=3)
    if mask&4:ok&=(supporters[:4].sum(0)>0)&(supporters[4:].sum(0)>0)
    if mask&8:ok&=(wins>loss+2)
    if mask&16:ok&=(wins>=2*loss)
    if mask&32:ok&=(mean-.55*supporters.max(0)/pairs>0)
    if mask&64:ok&=(mean-.94*supporters.max(0)/pairs>0)
    q=mean-se*z
    q[~ok]=-100;w=q.argmax(1)
    keep=q[ix,w]>p
    return keys[keep].copy(),w[keep].astype('u1')
CONSENSUS={
 'vote':'0,0.92,0.005,3,30,296,8',
 'joint':'0,0.8,0.005,7,30,296,6',
 'many':'0,0.8,0.005,15,30,296,6',
 'safe':'0,1.15,0.007,67,30,296,5',
 'surge':'0,0.65,0.002,11,30,296,8',
}
def make(raw,name):
    spec=OPTIONS.get(name,CONSENSUS.get(name,name))
    rule,params=parse(spec)
    fun=consensus if name in CONSENSUS else select
    keys,actions=fun(raw,*rule)
    return (name,params,(keys,actions))

def report(tag,st,opts,out,each,debug):
    budget(3220)
    raw=readfull(tag)
    if debug:
        select(raw,0,1.0,.008,6,debug=debug)
    specs=[make(raw,name)for name in opts]
    print('books',[(n,len(z[0]))for n,_,z in specs])
    data=training(41321670,'mixed',each)if st=='train'else validation(st)
    rows=evaluate(data,specs)
    target=HOME/(out+'.npz')
    assert not target.exists()
    np.savez_compressed(target,settings=np.array([x[0]for x in rows]),delta=np.stack([x[2]for x in rows]),group=data[-1],peer=np.take(data[0],data[2][:,1]),role=data[2][:,0])
    save(target.with_suffix('.json'),dict(tag=tag,pool=st,opts=opts,sha=sha(target),inputs=memo([HOME/(tag+'.npz'),BUILD/'narrows29Policy.py',Path(__file__)])))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('st');p.add_argument('out');p.add_argument('options',nargs='+')
    p.add_argument('--each',type=int,default=5);p.add_argument('--debug',type=int,default=0)
    a=p.parse_args()
    report(a.tag,a.st,a.options,a.out,a.each,a.debug)
