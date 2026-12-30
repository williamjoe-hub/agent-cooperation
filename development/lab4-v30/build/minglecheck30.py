from mingle30 import *
import argparse
sys.path.insert(0,str(TOP/'lab4-v24/build'))
import hold24,train6,neural_partner
def test(m,n=1200):
    spec=public()[m]
    k,b,g=layout(spec);info=local(k,g)
    rng=np.random.default_rng(4902019+m)
    floor=np.array(sorted(k.floor));counters=np.array(sorted(c for c in k.counters if k.dist[c]))
    base=np.zeros((n,89),'i');pos=[]
    for j in range(n):
        s,q=(rng.choice(floor,2,replace=False)*4+rng.integers(0,4,2)).tolist()
        h,v=rng.choice([1,3,5,9],2).tolist();t=int(rng.integers(400));i=int(rng.integers(2))
        ts=tuple(rng.choice([0,0,21,21,22,23,23,1,7,13,18,17,15],2).tolist())
        items=tuple(sorted((int(c),int(rng.choice([3,3,3,5,9])))for c in rng.choice(counters,int(rng.integers(0,6)),replace=False)))
        base[j,:8]=(s,q,i,h,v,ts[info[347]],ts[1-info[347]],t)
        for c,r in items:base[j,8+c]=r
        z=((s,q,h,v)if i==0 else(q,s,v,h))+(ts,items)
        pos.append((k,z,1-i,t))
    import ctypes as ct
    u=ct.CDLL(str(P/'minglehost30.dll'))
    u.lessons30.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p];u.lessons30.restype=None
    for kind in (1,2,3):
        obs=np.empty((n,151),'f')
        act=np.empty((n,22),'i')
        u.lessons30(info.ctypes.data,n,base.ctypes.data,kind,obs.ctypes.data,act.ctypes.data)
        other=np.zeros_like(obs);actions=np.zeros_like(act)
        if kind==1:
            other[:]=[neural_partner.feature(*arg)for arg in pos]
            wrong=(np.abs(other-obs)>1.e-5).any(1)
        else:
            for j,arg in enumerate(pos):other[j,:118],actions[j]=train6.encode_menu(*arg,('pose','distance')[kind-2])
            wrong=(np.abs(other[:,:118]-obs[:,:118])>1.e-5).any(1)|(actions!=act).any(1)
        if wrong.any():
            for j in np.flatnonzero(wrong)[:2]:
                print('mismatch',m,j,kind,pos[j][1:],np.flatnonzero((np.abs(other-obs)>1.e-5)[j])[:6])
                if kind!=1:print(act[j],actions[j])
        print(m,kind,'OK',int((~wrong).sum()),'/',n,flush=True)
        assert wrong.sum()<=2
def match(m,tag,step,n):
    import marshgpu30 as core
    spec=public()[m]
    k,b,g=layout(spec);info=local(k,g)
    names=students();init=np.array([tr.encode(k,tr.initial(spec,9091+i))[:2]for i in range(n)],'i')
    weights=core.model_read(HOME/'nets'/tag/f'net{step}.npz')
    net=core.Trainer(n,2048,weights)
    net.geo.set(info);net.peers.set(np.stack([vector(a,b,m)for a in names]))
    setup=core.config(n,init,names,np.random.default_rng(124564))
    setup[:,3]=np.arange(n)%len(names)
    out,actions,rng=net.rollout(setup,454748,True,debug=True)
    bad=0;invalid=0
    for r,row in enumerate(setup):
        i,s,q,l,_,_=row.tolist()
        path,kind,noise,temp=library(names[l])
        with np.load(path)as a:w=[a[k]for k in 'AaBbCc']
        temp*=float(row[4:5].view('f')[0])
        z=((s,q) if not i else(q,s))+(1,1,(23,23),())
        for t in range(400):
            v=actions[t,r]
            assert np.array_equal(v[:6],[z[i],z[i^1],z[i+2],z[3-i],z[4][info[347]],z[4][1-info[347]]])
            u=float(rng[t,r,1])
            if u<noise:a=int(u*5/noise)
            else:
                args=(k,z,i^1,t)
                if kind==1:
                    x=np.array([neural_partner.feature(*args)],'f');menu=np.arange(6)[None]
                    p=neural_partner.softmax(neural_partner.forward(x,w)[-1]/temp)
                else:
                    x,menu=train6.encode_menu(*args,('pose','distance')[kind-2])
                    menu=np.array([menu])
                    p=train6.distribution(train6.forward(np.array([x],'f'),w)[-1],menu,temp)
                a=menu[0,min(p.size-1,int((p.cumsum()<(u-noise)/(1-noise)).sum()))]
            if a!=v[7]:
                if bad<3:print('unexpected',t,r,kind,a,v[7])
                bad+=1
            z,bill=train6.step(k,z,int(v[6+i]),int(v[7-i]))
            assert bill==int(out[t,r,4])
    net.close()
    print('differences',bad,'decisions',n*400,'orders',np.round(out[:,:,4].sum(0).mean(),2))
    assert bad<max(5,n//5)
if __name__=='__main__':
    if sys.argv[1]=='gpu':
        budget(int(sys.argv[6]))
        match(int(sys.argv[2]),sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
    else:
        for m in sys.argv[1:]:test(int(m))

