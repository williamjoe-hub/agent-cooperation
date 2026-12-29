"""Matched public and generated-map ablations with fresh sampling streams."""
from train26 import *
import ctypes
from collections import defaultdict
U=ctypes.c_void_p
def go(dll='lattice26',entry='eval26'):
    lib=c.CDLL(str(HOME/(dll+('.dll'if os.name=='nt'else'.so'))))
    for name,args,out in [('prepare24',[I,I,I,U,U,I],I),('config26',[],None),('bank24',[I,U],None),(entry,[I]+[U]*5,None)]:
        fn=getattr(lib,name);fn.argtypes=args;fn.restype=out
    return lib
def arrange(m,group):
    if m>=1000:
        j=m-1000
        names=['warm','ppo'] if group=='all' else [group]
        for item in names:
            x=D/'frontier/runs/release-base'/f'{j}_{item}_4_1724003.json'
            tag='rl'+str(j)+'.npz'
            path=((D/'frontier'/'warm'if j>=8 else R/'unseen'/'actors')/tag if item=='warm' else pgfile(j,f'range-{replicate(j)}-128'))
            if not path.exists():continue
            seeds=[1724003+j*1733+7919*t for t in range(4)]
            yield item,path,seeds,x,x.parent.parent/'release-theta'/x.name
    else:
        groups={'dev':[1,2,16,17],'X':[31,32,33,37,38,39],'Y':[34,35,36,40,41,42],'raw':['scratch-2-96','scratch-2-64','wide-4-104','wide-4-200','wide-4-152']}
        for t in groups[group]:
            raw=group=='raw';name=t if raw else 'pg24_'+str(t)
            p=D/('scratchtest'if raw else 'pressure')
            y=p/'theta'/f'{m}_{name}.json';x=p/'base'/y.name
            if not x.exists()and not raw:x=D/'records'/'outside'/y.name
            if not x.exists()and not raw:x=D/'records'/'base'/y.name
            z=read(y) if y.exists() else read(x) if x.exists() else {}
            if not z:continue
            if raw:seeds=[z['seed']+7919*i+791*m for i in range(z['n'])]
            else:seeds=[z['seed']+10739*i+767*m for i in range(z['n'])]
            yield name,pgfile(m,name),seeds,x,y
def setup(lib,m,group):
    cfg=spec(m);o=initial(cfg,23);k=kitchen(o)
    if k.bridge:return None
    mask=np.ascontiguousarray(np.array(o['objects'],'i').ravel())
    if len(mask)>128:return None
    origins=[];randoms=[];rows=[];ps=[];xs=[];ys=[]
    for q,(name,p,seeds,x,y) in enumerate(arrange(m,group)):
        ps.append(p)
        b=len(seeds)
        left=read(x) if x.exists() else {}
        right=read(y) if y.exists() else {}
        if left and right:assert left.get('seed')==right.get('seed')
        bx=left.get('orders',right.get('ref',[[-1]*b]*2))
        by=right.get('orders',[[-1]*b]*2)
        for i in range(2):
            for j,s in enumerate(seeds):
                z=encode(k,initial(cfg,s))
                origins.append((i,q,*(z[1::-1]if j%2 else z[:2])))
                randoms.append(np.random.default_rng(s+2-i).random(400))
                rows.append([name,i,s,j])
                xs.append(bx[i][j]);ys.append(by[i][j])
    if not ps:return None
    data=concat(pad(m,p,len(mask))for p in ps)
    enter(lib,(ps,mask,data,None,k.w))
    return np.array(origins,'i'),np.array(randoms,'f'),rows,np.array(xs),np.array(ys)
def models(files):
    for f in files:
        tag,epochs=f.split(':')
        for n in epochs.split(','):
            w=HOME/tag/f'net{n}.npz'
            if not w.exists():continue
            with np.load(w)as d:p=concat(d[k]for k in 'AaBbCc')
            yield tag+'-'+n,p
def evaluate(lib,batch,model,fn='eval26'):
    starts,samples,rows,_,_=batch
    cnt=len(rows)
    out=np.zeros((cnt,20),'i');actions=np.empty((cnt,400),'u1')
    getattr(lib,fn)(cnt,*(p.ctypes.data if p is not None else None for p in (model,starts,samples,out,actions)))
    assert np.all(out[:,0]>=0)
    return out,actions
def run(args):
    guard(1400)
    lib=go()
    params=list(models(args.models))
    print('models',*[a for a,b in params],flush=True)
    stats=defaultdict(list)
    for group in args.groups:
        total=defaultdict(list)
        for m in args.maps:
            if (m>=1000)!=(group in ('warm','ppo','all')):continue
            a=setup(lib,m,group)
            if not a:continue
            starts,samples,rows,x,y=a
            result=dict(rows=rows,base=x.tolist(),theta=y.tolist(),models={})
            total['base'].extend(x.tolist());total['theta'].extend(y.tolist())
            line=[]
            for name,f in params:
                v,acts=evaluate(lib,a,f)
                result['models'][name]=dict(totals=v.sum(0).tolist(),orders=v[:,0].tolist())
                assert np.all(v[:,0]==v[:,13]+v[:,17])
                total[name].extend(v[:,0].tolist())
                line.append(str(v[:,0].sum()))
            print(group,m,len(x),x.sum(),y.sum(),' '.join(line),flush=True)
            save(HOME/'assessment'/args.out/f'{m}_{group}.json',result)
        if total:print('per game',group,[(name,round(float(np.mean([x for x in v if x>=0])),4) if max(v)>=0 else None,sum(x==0 for x in v))for name,v in total.items()],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out');p.add_argument('--maps',type=int,nargs='+',default=[0,1,4,5,6,7,9])
    p.add_argument('--groups',nargs='+',default=['dev','X','raw'])
    p.add_argument('--models',nargs='+',default=['cross:0,500,1000,1450','field:500,1000,1550','ring:500,1000,1250'])
    run(p.parse_args())
