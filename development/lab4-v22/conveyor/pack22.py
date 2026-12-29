"""Pack portable uint64 -> uint8 response tables from offline training."""
from pathlib import Path
import sys,numpy as np
D=Path(__file__).resolve().parent
def pack(variants,tag='p'):
    items={}
    for m,g in variants:
        for i in (0,1):
            stem=f'{m}_{g}_{i}'
            data=np.fromfile(D/'train'/f'{tag}{stem}.data',dtype='<u8,<u4,<u4')
            keys=data['f0']
            if m==8:
                data=data[((keys>>25)&511)//4%9<4]
            if m==2:
                # Only the supplier uses this rule mixture.
                data=data[((keys>>25)&511)//4%5==1]
            if m==3:
                data=data[((keys>>25)&511)//4%9>4]
            keys=data['f0']
            assert (keys[1:]>keys[:-1]).all()
            items['k'+stem]=keys.copy()
            items['a'+stem]=data['f1'].astype('u1')
            print(stem,len(keys))
    np.savez_compressed(D/'conveyor22.npz',**items)
    print('bytes',sum(v.nbytes for v in items.values()),'compressed',(D/'conveyor22.npz').stat().st_size)
if __name__=='__main__':
    pack([(int(m),int(g))for m,g in sys.argv[1:]])

