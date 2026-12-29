from dynamics import encode
from flow19 import lookup
from sign19 import Record
import numpy as np
def load(c,m):
    from test20 import book
    if c.prefix in ('gate','predict'):
        tags={'1':{2:'dense',3:'action'},'4':{1:'smooth'},'5':{},'6':{1:'relay'},'7':{2:'dense',3:'action'},'9':{1:'relay',3:'action'}}
        from lab20 import D,read
        if c.prefix=='predict':
            with np.load(D/f'train/posterior{m}.npz')as z:predictor=z['keys'],z['prob']
            tags['4'][3]='action'
            return int(m),np.asarray(read(D/'belief.json')[m]),{g:book(v,m,g)[:2] for g,v in tags[m].items()},predictor
        return int(m),np.asarray(read(D/'belief.json')[m]),{g:book(v,m,g)[:2] for g,v in tags[m].items()}
    return book(c.prefix,m,c.group)[:2],c.group
def move(e,obs,old,mode,extra):
    if mode>=40:
        import bayes20
        return bayes20.move(e,obs,old,extra,mode)
    if mode>=30:
        import trial20 as play20
        return play20.move(e,obs,old,extra,mode)
    book,g=extra
    k,i=e.k,e.role;t=obs['step'];z=encode(k,obs)
    if not hasattr(e,'match20'):e.match20=Record()
    r=e.match20
    r.update(k,z,i)
    def keep():return r.sent(old(e,obs))
    if t>=379 or r.repeat>=4 or r.stall>=6 or r.freeze>=20:return keep()
    if mode==21 and (r.repeat>=2 or r.stall>1 or r.n<10):return keep()
    if mode==22 and (r.n<12 or (g==0 and r.error()>.16) or (g==1 and r.error()<.145)):return keep()
    b=lookup(k,z,i,book,1 if g==1 else 2)
    if b is None or (r.repeat>=2 and r.last==b and b!=4):return keep()
    if b is not None:
        e.response.reset_motion();e.exchange.clear();r.decisions+=1
    return r.sent(b)

