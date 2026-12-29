"""Public ally model. Restricted MDP expansion and time-dependent solution."""
from lab27 import *
from bench25 import RULES
from dynamics import initial,encode
from core import kitchen
import argparse,subprocess,struct
rail=D27/'rail'
def board(m):
    spec=public()[m];k=kitchen(initial(spec,1))
    desc=[str(k.w),str(len(spec['grid'])),*map(lambda x:x.replace(' ','.'),spec['grid'])]
    sp=[]
    for i in range(230):
        a,b=encode(k,initial(spec,31871234+470*i))[:2]
        sp.extend([f'{a} {b}',f'{b} {a}'])
    return ('\n'.join(desc+sp)+'\n').encode()
def rows(m,names,source='chalk',tag='base'):
    inputs=[];origins=[]
    for n in names:
        p=ROOT/'studies'/source/tag/f'{m}-{n}.npz'
        with np.load(p,allow_pickle=False)as f:t=f['tr']
        roles=np.broadcast_to(np.arange(2,dtype='u4')[:,None,None],t.shape[:-1])
        tt=np.broadcast_to(np.arange(400,dtype='u4')[None,None,:],t.shape[:-1])
        ix=t[:,:,:,11]<4
        z=t[ix].astype('u8').T
        it=z[20]+(z[21]<<8)+(z[22]<<16)
        key=(it<<34)|(z[0]<<25)|(z[1]<<16)|((z[2]//2)<<13)|((z[3]//2)<<10)|(z[4]<<5)|z[5]
        q=np.empty(key.shape,'u8,u4,u4')
        q['f0']=key;q['f1']=tt[ix];q['f2']=roles[ix]
        inputs.append((p.relative_to(ROOT).as_posix(),sha(p)));origins.append(q)
    return np.concatenate(origins),inputs
def run(m,a):
    guard(max(2450,a.guard+int(a.cap/3800)))
    root=rail/a.out
    root.mkdir(exist_ok=True)
    p=root/f'm{m}'
    inputs,ids=rows(m,RULES)
    limit=a.cap
    
    pfx=str(p.relative_to(ROOT))
    base=[12,15,15,21.7,13,10.8,13.8,12.,8.9,10.5][m]
    args=[('../lab4-v26/build/rail/solve26.exe' if not a.revised else 'build/rail/rail27s.exe'),pfx,limit,a.kind,a.items,a.mode,a.gamma,a.penalty,base*a.rate,a.beam,a.width,a.duration,a.depth,a.phases,a.role,a.trials,a.side,a.variant]
    sig=dict(cmd=args,core={q:sha(D/'rail'/q)for q in ['solve26.cpp','counter24.cpp','search.cpp']},inputs=ids,board=hashlib.sha256(board(m)).hexdigest(),baseline=ANCHOR27,revised=sha(rail/'rail27.cpp')if a.revised else None)
    summary=p.with_suffix('.json')
    if summary.exists():
        d=read(summary)
        assert d['setup']==json.loads(json.dumps(sig))
        assert d['digest']==sha(p.with_suffix('.npz'))
        return
    print(a.out,'starting',m,flush=True)
    inputs.tofile(p.with_suffix('.init'))
    with p.with_suffix('.log').open('wb')as log:
        subprocess.run(list(map(str,args)),cwd=ROOT,check=True,input=board(m),stdout=log,stderr=subprocess.STDOUT)
    raw=np.fromfile(p.with_suffix('.raw'),'u8,i4,i4')
    assert np.all(raw['f0'][1:]>raw['f0'][:-1])
    assert (raw['f1']>=0).all() and (raw['f1']<=5).all()
    np.savez_compressed(p.with_suffix('.npz'),keys=raw['f0'],actions=raw['f1'].astype('u1'),count=raw['f2'])
    lines=p.with_suffix('.log').read_text().splitlines()
    save(summary,dict(setup=sig,digest=sha(p.with_suffix('.npz')),rows=len(raw),log=lines))
    print(a.out,m,' '.join(lines[-4:]),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out');p.add_argument('maps',nargs='+',type=int)
    for k,d in dict(cap=675000,kind=3,items=2,mode=7,gamma=.995,penalty=.48,rate=.89,beam=3,width=240,duration=150,depth=108,phases=3,role=0,trials=45000,guard=5100,side=0,variant=0).items():p.add_argument('--'+k,type=type(d),default=d)
    p.add_argument('--revised',action='store_true')
    args=p.parse_args()
    for m in args.maps:run(m,args)


