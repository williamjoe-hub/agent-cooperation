"""Export checked feedback choices, never sampled rollouts or local actor parameters."""
from narrows29Policy import *

def export(training_run,rule,name):
    budget(3220)
    desc=read(DB/(training_run+'.json'))
    assert desc['phase']=='done'
    src=DB/(training_run+'.npz')
    assert sha(src)==desc['archive']
    assert all(n.startswith('mix') and int(n[3:].split('-')[0])in (118,119,120,121,131,132,133,134) for n in desc['roster'])
    raw=readrun(training_run)
    criteria,settings=parse(rule)
    keys,actions=select(raw,*criteria)
    assert len(keys)>0
    from narrows29 import stamp
    rank=np.argsort(keys)
    a=actions[rank];k=keys[rank]
    assert np.all(k[1:]>k[:-1])
    assert np.max(a)<=5
    for u,x in zip(a,k):
        p,q,h,g,v,w,b=unpack_key(x)
        assert u!=b and 0<=b<=5
        assert stamp((p,q,h,g,(v,w),()),0,b)==int(x)
        assert stamp((q,p,g,h,(v,w),()),1,b)==int(x)
    dest=DB/('narrows29_'+name+'.npz')
    assert not dest.exists()
    np.savez_compressed(dest,keys=k,actions=a)
    meta=dict(source=training_run,rule=rule,settings=settings,keys=len(k),digest=sha(dest),checks=memo([
        src,DB/(training_run+'.json'),BUILD/'narrows29.py',BUILD/'narrows29Policy.py',Path(__file__)]))
    save(dest.with_suffix('.json'),meta)
    print(name,meta['keys'],settings,meta['digest'])

if __name__=='__main__':export(*sys.argv[1:])
