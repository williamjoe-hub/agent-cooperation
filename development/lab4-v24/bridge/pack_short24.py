"""Exact storage for the three-slot finite-horizon service policies."""
from pathlib import Path
import numpy as np,sys,time
D=Path(__file__).parent.resolve()
def pack(tag,side):
    with open(D/(tag+'.codes'),'rb')as f:
        nx,ny=np.fromfile(f,'i4',count=2)
        poses=np.fromfile(f,'i4',count=2*512*10).reshape(2,512,10).astype('u1')
        keys=np.fromfile(f,'i4')
    table=np.memmap(D/(tag+'.actions'),'u1',mode='r').reshape(-1,len(keys))
    # Invalid entries use code zero. All other entries are exact horizons.
    rows=np.zeros((nx,ny,27,24,24),'u2');off=[0];values=[]
    for j in range(nx):
        spans=int(ny)*27*24*24
        use=keys//spans==j
        data=np.ascontiguousarray(table[:,use].T)
        uniq,ids=np.unique(data.view('V'+str(data.shape[1])),return_inverse=True)
        matrix=uniq.view('u1').reshape(-1,data.shape[1])
        assert np.array_equal(matrix[ids.reshape(-1)],data)
        assert len(uniq)<65535
        rows[j].reshape(-1)[keys[use]%spans]=ids.reshape(-1)+1
        values.append(matrix);off.append(off[-1]+len(uniq))
    seq=np.concatenate(values)
    if seq.shape[1]%3:seq=np.pad(seq,((0,0),(0,-seq.shape[1]%3)),mode='edge')
    s=seq.reshape(len(seq),-1,3)
    digits=s[:,:,0]+6*s[:,:,1]+36*s[:,:,2]
    for j,pow6 in enumerate((1,6,36)):assert np.array_equal((digits//pow6)%6,s[:,:,j])
    print('circuit',tag,nx,ny,rows.nbytes,len(digits),digits.nbytes,flush=True)
    prefix='r'+str(side)
    return {prefix+'p':poses,prefix+'o':np.asarray(off,'i4'),prefix+'i':rows,prefix+'a':digits}
def run(tags):
    t0=time.time()
    all={}
    for i,tag in enumerate(tags):
        all.update(pack(tag+str(i),i))
    out=D/'circuit24.npz'
    np.savez_compressed(out,**all)
    print(out.stat().st_size,sum(x.nbytes for x in all.values()),round(time.time()-t0,2),flush=True)
if __name__=='__main__':run(sys.argv[1:3])
