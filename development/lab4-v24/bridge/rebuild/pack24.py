"""Lossless trajectory dictionary compression of stove finite-horizon policy tables."""
import numpy as np,sys,time
from pathlib import Path
D=Path(__file__).parent.resolve()
def pack(code,tag):
    with (D/f"{code}.codes").open("rb")as f:
        x,y=np.fromfile(f,'i4',count=2)
        poses=np.fromfile(f,'i4').reshape(2,512,10).astype('uint8')
    nx=int(x)* (3 if code[0]in 'cdef'else 1)
    table=np.memmap(D/f"{code}.actions",'uint8',mode='r').reshape((-1,nx,y,24,24))
    slices=[];offset=[0];idx=[]
    for j in range(nx):
        raw=np.ascontiguousarray(table[:,j].reshape(len(table),-1).T)
        unique,inv=np.unique(raw.view('V'+str(len(table))),return_inverse=True)
        acts=unique.view('uint8').reshape(-1,len(table))
        if len(acts)>=65536:raise ValueError("dictionary overflow")
        inv=inv.reshape(-1)
        assert np.array_equal(acts[inv],raw)
        idx.append(inv.astype('uint16'))
        offset.append(offset[-1]+len(acts))
        slices.append(acts)
    rev=np.stack(idx).reshape(nx,y,24,24)
    ind=np.array(offset,dtype='int32')
    effect=np.concatenate(slices,axis=0)
    if effect.shape[1]%3:effect=np.pad(effect,((0,0),(0,-effect.shape[1]%3)),mode='edge')
    triplets=effect.reshape(len(effect),-1,3)
    digits=triplets[:,:,0]+6*triplets[:,:,1]+36*triplets[:,:,2]
    for j,pow6 in enumerate((1,6,36)):assert np.array_equal((digits//pow6)%6,triplets[:,:,j])
    effect=digits
    print(tag,nx,len(table),rev.nbytes,ind[-1],effect.nbytes,flush=True)
    return {tag+'p':poses,tag+'o':ind,tag+'i':rev,tag+'a':effect}
def main():
    books={}
    t0=time.time()
    for side in range(2):
        for mode in (2,4):
            code=('a' if mode==2 else 'c')+str(mode)+str(side)+'0'
            books.update(pack(code,'b'+str(side)+str(mode)))
    path=D/"stove24.npz"
    np.savez_compressed(path,**books)
    print(path.stat().st_size,sum(x.nbytes for x in books.values()),round(time.time()-t0,2))
if __name__=='__main__':main()
