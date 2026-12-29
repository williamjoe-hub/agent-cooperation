"""Exact indexing with a small high-word directory and packed action bits."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import sys,hashlib
D=Path(__file__).resolve().parent

@lru_cache(2)
def load(path):
    with np.load(path,allow_pickle=False)as f:
        return {name[2:]:(f[name],f['i_'+name[2:]],f['a_'+name[2:]])for name in f.files if name.startswith('b_')}

def lookup(table,key):
    if table is None:return
    blocks,starts,moves=table
    q=key>>29
    j=int(blocks.searchsorted(np.uint64(q)))
    if j>=len(blocks) or int(blocks[j])!=q:return
    row=moves[int(starts[j]):int(starts[j+1])]
    val=(key&0x1fffffff)<<3
    i=int(row.searchsorted(np.uint32(val)))
    if i<len(row) and int(row[i])>>3==val>>3:return int(row[i])&7

def pack(tag,source):
    dest={}
    a=0
    with np.load(D/(source+'.npz'),allow_pickle=False)as f:
        for name in sorted(f.files):
            if not name.startswith('k_'):continue
            label=name[2:];x=f[name];y=f['a_'+label]
            assert x.dtype==np.uint64 and np.all(x[1:]>x[:-1])and y.max()<6
            buckets,ix=np.unique(x>>29,return_index=True)
            ix=np.r_[ix,len(x)].astype(np.uint32)
            out=((x.astype(np.uint32)<<3)|y).astype(np.uint32)
            assert np.all((out&7)==y)
            assert np.all(((np.repeat(buckets,np.diff(ix).astype(np.int64))<<29)|(out>>3))==x)
            for z,v in (('b_',buckets),('i_',ix),('a_',out)):dest[z+label]=v
            a+=len(x)
            print(label,len(x),len(buckets),sum(v.nbytes for v in (buckets,ix,out)))
    path=D/(tag+'.npz')
    np.savez_compressed(path,**dest)
    data=load(path);rng=np.random.default_rng(4183173)
    with np.load(D/(source+'.npz'),allow_pickle=False)as f:
        for label,table in data.items():
            x=f['k_'+label];y=f['a_'+label]
            selected=np.r_[rng.choice(len(x),10000),0,len(x)-1]
            for i in selected:
                assert lookup(table,int(x[i]))==int(y[i])
                code=int(x[i])+int(rng.integers(-8,9))
                j=int(x.searchsorted(np.uint64(code)))
                expected=int(y[j])if j<len(x)and int(x[j])==code else None
                assert lookup(table,code)==expected
    print('rows',a,'raw',sum(q.nbytes for q in dest.values()),'zip',path.stat().st_size,'sha256',hashlib.sha256(path.read_bytes()).hexdigest())
if __name__=='__main__':pack(*sys.argv[1:])
