from dynamics import encode
from flow19 import lookup
from sign19 import Record
import numpy as np
def load(c,m):
    from lab21 import D
    if c.prefix=='model':
        from lab21 import read,P20
        with np.load(D/f'train/witness{m}.npz')as f:
            predictor=f['keys'],f['prob']
        books={}
        for g in (0,1,3):
            x=np.fromfile(D/f'train/cycle{m}_{g}.data',dtype='u8,u4,u4')
            books[g]=(np.ascontiguousarray(x['f0']),x['f1'].astype('u1'))
        return int(m),books,predictor,np.asarray(read(P20/'build/belief.json')[m])
    if c.prefix=='cycle' or c.prefix.startswith('roll') or c.prefix.startswith('pilot'):
        x=np.fromfile(D/'train'/f'{c.prefix}{m}_{c.group}.data',dtype='u8,u4,u4')
        return (np.ascontiguousarray(x['f0']),x['f1'].astype('u1')),c.group
    return None
def move(e,obs,old,mode,extra):
    if mode>=50:
        import refine21
        return refine21.choose(e,obs,old,extra,mode)
    if mode>=40:
        import explore21 as canteen21
        return canteen21.choose(e,obs,old,extra,mode)
    if mode>=30:
        import rescue21
        return rescue21.choose(e,obs,old,mode)
    k,i=e.k,e.role
    z=encode(k,obs);t=obs['step']
    book,g=extra
    if not hasattr(e,'match21'):e.match21=Record()
    r=e.match21
    r.update(k,z,i)
    def keep():return r.sent(old(e,obs))
    if r.repeat>=4 or r.stall>=6 or r.freeze>=22 or t>=380:return keep()
    if mode==21 and (r.n<10 or (g==0 and r.error()>.15) or (g and r.error()<.145)):return keep()
    if mode==22 and (r.n<20 or r.repeat>=3):return keep()
    b=lookup(k,z,i,book,1 if g==1 else 2)
    if b is None or (r.repeat>=2 and r.last==b and b!=4):return keep()
    e.response.reset_motion();e.exchange.clear();r.decisions+=1
    return r.sent(b)
