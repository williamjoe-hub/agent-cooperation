"""Distill branch votes into a checked lookup table with neither rollouts nor player models."""
from narrow30select import *
def publish(tag,choice,target):
    raw=readfull(tag)
    if tag=='tail':
        from narrow30tail import makeend
        n,cfg,(keys,actions)=makeend(raw,choice)
    else:n,cfg,(keys,actions)=make(raw,choice)
    if not len(keys):raise ValueError('empty book')
    rank=np.argsort(keys)
    keys,actions=keys[rank],actions[rank]
    for x,y in zip(keys,actions):
        p,q,h,g,v,w,b=unpack_key(x)
        assert b!=int(y)and 0<=int(y)<=5
    src=HOME/(tag+'.json')
    dst=HOME/(target+'.npz')
    assert not dst.exists()
    np.savez_compressed(dst,range=np.array(cfg,'i'),keys=keys,actions=actions)
    data=dict(inputs=memo([HOME/'narrow30.py',HOME/'narrow30select.py',BUILD/'narrows29Policy.py',src,Path(__file__)]),config=cfg,book=choice,tag=tag,count=len(keys),sha=sha(dst))
    save(HOME/(target+'.json'),data)
    print(target,data['count'],cfg,data['sha'])
if __name__=='__main__':publish(*sys.argv[1:])
