"""Independent connected rollouts on procedural worlds with explicit role balance."""
from bench25 import *
import bench25
from landmates26 import peer,world
from relaymates import terrain
from exotic25 import bob

def who(j,p):
    if p<4:return 'live%d-%d'%(peer(j),p*32)
    if p==4:return ('lake','jade','ocean','tulip','orchid','plum')[(j*5+j//4+2)%6]
    if p==5:return RULES[(j*7+j//4)%3]
    return RULES[p-6]
def layout(j):
    return terrain(world(j))
sets={'pilgrim':(64,96),'trainco':(0,64),'proofco':(96,128)}
def main(a):
    guard(a.guard)
    src=init_src(a.tag);sys.path.insert(0,str(src))
    if a.tag.startswith('test-'):
        from patches26 import install
        install(a.tag[5:])
    from submission import Agent
    ref=archive(src)
    sys.path.append(str(V))
    import hold24
    sys.path[:0]=[str(src),str(D)]
    agent=Agent(src)
    first,end=sets[a.name]
    for j in range(first+a.offset,end if a.limit==0 else min(end,first+a.limit),a.mod):
        m=world(j);spec=layout(j)
        bench25.public=lambda:{m:spec}
        assert not kitchen(initial(spec,76)).bridge
        folder=R/'studies'/a.name/a.tag;folder.mkdir(parents=True,exist_ok=True)
        sums=[]
        for ix in a.groups:
            partner=who(j,ix)
            tgt=folder/f'{m}-{partner}.json'
            params=dict(agent=ref,peer=sha(file(m,partner)) if ix<4 else partner,geometry=spec['map_hash'],seed=a.seed,n=a.n,script=sha(__file__))
            if tgt.exists():
                r=read(tgt);assert r['cfg']==params,tgt
            else:
                guard(a.guard-600)
                tic=time.perf_counter()
                r,hist=run_one(agent,bob if ix==4 else Local,m,partner,a.n,a.seed,True)
                np.savez_compressed(tgt.with_suffix('.npz'),tr=hist)
                r.update(cfg=params,elapsed=round(time.perf_counter()-tic,3),episode_set=j,partner_group=ix)
                save(tgt,r)
            sums.append(r['orders'])
            print(a.tag,j,m,ix,round(float(np.mean(r['orders'])),3),sum(int(y)==0 for y in np.array(r['orders']).ravel()),np.asarray(r['hits']).sum((0,1)).tolist(),'wall',r['elapsed'],flush=True)
        print('done',j,round(float(np.mean(sums)),3),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('tag');p.add_argument('--groups',nargs='+',type=int,default=[0,2,3,4,5])
    for key,v in dict(seed=13861733,n=3,guard=5100,mod=1,offset=0,limit=0).items():p.add_argument('--'+key,type=int,default=v)
    main(p.parse_args())
