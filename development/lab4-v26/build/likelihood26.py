"""Evaluate the evidence available from an episode prefix against our own BC priors."""
from rollinfo25 import *
from mimic26 import feature,transitions,assess
import mimic26
HOME=D/'clues'
def pack():
    d={}
    for j,(ix,ep) in enumerate([(0,15),(1,24),(5,15)]):
        with np.load(D/'students'/str(ix)/f'net{ep}.npz')as z:
            for key in 'AaBbCc':d[key+str(j)]=z[key]
    HOME.mkdir(exist_ok=True)
    out=HOME/'moves.npz'
    if not out.exists():np.savez_compressed(out,**d)
    return out
def batch(m,spec,n,group='probe',tag='base'):
    p=path(tag,m,n,group);tgt=HOME/group/tag/f'{m}-{n}.npz'
    if not p.exists():return
    if tgt.exists():
        with np.load(tgt,allow_pickle=False)as z:return z['a']
    data=get(tag,m,n,group)
    xs=[];ls=[]
    k=kitchen(initial(spec,14))
    for u,episode in enumerate(data):
        i=int(u>=len(data)//2)
        z=(int(episode[0,i]),int(episode[0,1-i]),1,1,(23,)*len(k.pots),())
        for t,r in enumerate(episode[:112]):
            x=z
            assert x[2+i]==r[2]and x[i]==r[0]
            z,_=step(k,x,int(r[6+i]),int(r[7-i]))
            xs.append(feature(k,x,1-i,t))
            poss=transitions(k,x,z,i,int(r[6]))
            assert r[7] in poss
            ls.append([j in poss for j in range(6)])
    weights=mimic26.get(pack())
    aux=assess(np.asarray(xs,'f'),np.asarray(ls,'f'),weights).reshape((len(data),112,-1))
    ans=aux.cumsum(1)/np.arange(1,113)[None,:,None]
    tgt.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(tgt,a=ans.astype('f'),source=sha(p.with_suffix('.npz')),engine=sha(D/'mimic26.py'))
    return ans
def groups(m):
    if m in (2,8):return ('core','bc','crew','long','evolve','novice')
    return ('core','bc','evolve','meals','cold')
def gather(m):
    for g in groups(m):
        rows=[]
        for n in BC if g=='bc'else deck(g,m):
            if available()<3500:guard(4800)
            y=batch(m,public()[m],n)
            if y is not None:rows.append(y)
        if rows:
            all0=np.concatenate(rows)
            print(m,g,len(all0),'mean',np.round(all0[:,50].mean(0),3),'quantiles',np.round(np.quantile(all0[:,50,0],[.1,.25,.5,.75,.9]),3),flush=True)
if __name__=='__main__':
    guard(4900)
    pack()
    for q in sys.argv[1:]:gather(int(q))

