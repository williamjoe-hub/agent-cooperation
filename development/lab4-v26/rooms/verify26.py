from b26 import *
from blindplan26 import HOLD
from paired26 import school
def run(tag,release):
    assert os.getenv('PACKED') and SRC==W/'site'
    import chamber26,compass26,oven26,port26,ledger26,pan26
    for z in (chamber26,compass26,oven26,port26,ledger26,pan26,submission):
        assert Path(z.__file__).parent==SRC,z.__file__
    folder=W/release
    manifest=read(folder/'manifest.json')
    for name,entry in manifest['files'].items():
        assert sha(SRC/name)==entry['sha256']==sha(folder/'agent'/name)
    data={}
    agent=submission.Agent(SRC)
    for peer in ('live0-128','pg24_11','bc_opal','paired','balanced','patient'):
        if available()<4200:guard(4200)
        if peer=='paired':
            source='teachers';peer='delivery';n=16;seed=5273995
        else:source='dev';n=8;seed=9312832
        out=W/'studies'/source/tag/f'9-{peer}.npz'
        if not out.exists():continue
        a,t=run_one(agent,local26,9,peer,n,seed,True)
        ref=np.load(out)['tr']
        assert np.array_equal(t,ref),(peer,int((t!=ref).sum()),np.argwhere(t!=ref)[:6])
        times=np.array(a['times']);data[peer]=dict(steps=int(t.shape[0]*t.shape[1]*400),agent_wall=float(times[:,1].sum()),peak=float(times[:,0].max()))
        print('exact',peer,data[peer],flush=True)
    k=kitchen(initial(public()[9],144))
    actor=agent
    for name in ('live0-128','balanced'):
        tr=np.load(W/'studies'/'dev'/tag/f'9-{name}.npz')['tr']
        v=read(W/'studies'/'dev'/tag/f'9-{name}.json')
        for side in (0,1):
            for j in (3,0):
                o=initial(public()[9],v['seeds'][j])
                if j%2:o['players'].reverse()
                actor.reset([v['seeds'][j]+1+side],side)
                for t,row in enumerate(tr[side,j]):
                    u=actor.act_batch([o])[0]
                    assert u==row[6],(name,j,t,u,row[6])
                    w=int(row[7]);prev=encode(k,o)
                    q,_=step(k,prev,*((w,u)if side else (u,w)))
                    o=decode(k,q,t+1)
    data['reset_singletons']=8
    save(folder/'exact.json',data)
if __name__=='__main__':guard(4200);run(*sys.argv[1:])

