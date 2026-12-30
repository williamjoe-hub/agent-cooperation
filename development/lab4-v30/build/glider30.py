"""Training-only simulator for receding-horizon rule search on public maps."""
from setup30 import *
sys.path.insert(0,str(src30('dory')))
from dynamics import initial,step,encode
from core import kitchen
from cross import routes,intend
from option25 import paths
from functools import lru_cache
import ctypes as ct,argparse,time
U=ct.c_void_p;I=ct.c_int
def addr(q):return None if q is None else q.ctypes.data
def dll(name='glider30'):
    d=ct.CDLL(str(P/(name+'.dll')))
    for k,fmt in [('init30','pppp'),('assess30','piip'),('search30','piiiiippp'),('guide30','piiiiiiiipppppp')]:
        a=getattr(d,k);a.argtypes=[U if v=='p'else I for v in fmt];a.restype=I
    return d
hands=(1,3,5,9)
def pack(z,i=0):
    rec=np.zeros(16,'u1')
    rec[:4].view('u2')[:]=(z[i],z[i^1]);rec[4:6]=[hands.index(z[i+2]),hands.index(z[3-i])]
    rec[6:8]=(*z[4],23)[:2]
    assert len(z[5])<=6
    rec[8:8+len(z[5])]=sorted(c+(hands.index(h)-1)*81 for c,h in z[5])
    rec[14]=len(z[5]);rec[15]=i
    return rec
def unpack(k,rec):
    i=int(rec[15]);a,b=rec[:4].view('u2').tolist()
    h,v=(hands[f] for f in rec[4:6])
    return ((b,a,v,h) if i else(a,b,h,v))+(tuple(rec[6:6+len(k.pots)].tolist()),tuple(sorted((c%81,hands[c//81+1])for c in rec[8:8+rec[14]].tolist())))
def setup(spec,who='glider30'):
    d=dll(who)
    k=kitchen(initial(spec,819));assert not k.bridge and len(k.pots)in (1,2)
    n=k.w*len(spec['grid']);v=np.zeros(n+2,'i');v[:2]=(k.w,n)
    v[2:]=1
    for j,a in enumerate((k.floor,k.counters,k.onions,k.plates,k.goals,*[(c,)for c in k.pots])):
        v[np.array(list(a),'i')+2]=j
    r=np.full((324,81),9999999,'i')
    m=np.zeros((324,6),'i')
    p=np.full((324,81),90,'i')
    for s in k.moves:
        m[s]=k.moves[s]
        for c,(dist,act)in routes(k,s).items():
            r[s,c]=dist*4096+c*16+act
        for c,q in paths(k,s).items():
            p[s,c]=q.d
    assert d.init30(*map(addr,(v,m,r,p)))==len(k.pots)
    d.start30()
    return k,d
def starts(k,spec,count,seed):
    return np.stack([pack(encode(k,initial(spec,seed+j)),j%2)for j in range(count)])
def sample(d,z,style=0,width=45,depth=91,left=400,repl=41,params=None,seed=133,slot=4,mode=3):
    n=len(z);r=np.zeros((n,4),'i')
    rng=np.random.default_rng(max(0,seed))
    noise=None if seed<0 else rng.random((n,left,2),dtype='f')
    states=np.empty((n,left,16),'u1');a=np.empty((n,left,2),'u1');y=np.empty((n,left),'i')
    assert z.shape==(n,16)and z.dtype=='u1'and z.flags.c_contiguous
    rc=d.guide30(addr(z),n,style,width,depth,left,repl,slot,mode,*map(addr,(params,noise,r,states,a,y)))
    assert rc==0,rc
    return r,states,a,y
def assess(d,k,states,actions,style):
    z=states.reshape(-1,16).copy();n=len(z)
    raw=z.copy()
    ans=np.zeros((n,5),'i');ans[:,2:4]=actions.reshape(-1,2)
    assert d.assess30(addr(z),n,style,addr(ans))==16
    for j,i in enumerate(raw[:,15].tolist()):
        q=unpack(k,raw[j])
        a=intend(k,q[1-i],q[3-i],q[2+i],q[4],q[5],style)
        expect=6 if a<0 else 7 if a<4 and k.moves[q[1-i]][a]//4==q[i]//4 else a
        assert expect==ans[j,0],(j,q,style,i,expect,ans[j])
        w,r=step(k,q,*ans[j,2:4].tolist()[::1-2*i])
        assert w==unpack(k,z[j])and r==ans[j,4],(j,q,i,w,unpack(k,z[j]),ans[j])
    return n
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('maps',nargs='+',type=int)
    for name,v in dict(width=48,depth=130,slot=4,mode=3,n=8,seed=15156,guard=2660,repl=46,test=1).items():ap.add_argument('--'+name,type=int,default=v)
    ap.add_argument('--dry',action='store_true')
    cfg=ap.parse_args()
    budget(cfg.guard)
    for m in cfg.maps:
        spec=public()[m];k,d=setup(spec)
        z=starts(k,spec,cfg.n,cfg.seed+35000*m)
        for j in range(3):
            st=time.time()
            r,h,x,y=sample(d,z,j,cfg.width,cfg.depth,400,cfg.repl,None,-1 if cfg.dry else cfg.seed+1000*j+m,cfg.slot,cfg.mode)
            dur=time.time()-st
            if cfg.test:assess(d,k,h[:cfg.test],x[:cfg.test],j)
            print(m,j,r.mean(0).round(3).tolist(),'time',round(dur,2),r[:,0].tolist()[:24],flush=True)

