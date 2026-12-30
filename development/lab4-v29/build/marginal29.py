"""Partner model weighted by the probability of observing their position and workload.
Train on the seven designated local PPO peers only. New evaluation actors are never read.
"""
from common29 import *
import argparse,struct,subprocess
import forecastmdp28 as ref, train27 as tr
from core import kitchen
from dynamics import initial
RAIL=BUILD/'rail'
LIB=OLDB/'rail'
def generate():
    p=(LIB/'learn28.cpp').read_text('utf-8')
    h=(LIB/'peernet28.hpp').read_text('utf-8')
    def sub(orig,target):
        nonlocal p
        assert p.count(orig)==1,orig
        p=p.replace(orig,target)
    h=h.replace('float tau,mix;','''float tau,mix,influence,conservative,fallout;
vector<float> context29;
inline int feature29(const State& z){
    int x=z.s[1],h=z.h[1]>>1,other=z.h[0]>>1;
    int bins=(z.p[0]<=20)+2*(np>1&&z.p[1]<=20);
    return ((x*5+h)*5+other)*4+bins;
}''')
    h=h.replace('if(f.peek()!=EOF)abort();','''f.read((char*)&influence,4);f.read((char*)&conservative,4);f.read((char*)&fallout,4);
    context29.resize(4*W*H*5*5*4*n);
    f.read((char*)context29.data(),sizeof(float)*context29.size());
    if(!f||f.peek()!=EOF)abort();''')
    h=h.replace('for(auto &v:population)v.logits(z,tau,(1.f-mix)/population.size(),p);','''const auto w=context29.data()+feature29(z)*population.size();
    int idx=0;
    for(auto &v:population){
        float mass=(1.f-influence)/population.size()+influence*w[idx++];
        v.logits(z,tau,(1.f-mix)*mass,p);
    }''')
    sub('#include "peernet28.hpp"',h)
    sub('int mask;', 'int mask;\nvector<pair<int,int>> restart;')
    sub('float f=e.r+discount*value(e,u.p);','''float f=e.r+discount*value(e,u.p);
                    if(u.best>=0&&__builtin_ctz(rem)!=u.best&&iter<epochs-1)f-=responses28::conservative;''')
    sub('-.75f-e.r','-responses28::fallout-e.r')
    sub('int u=sampleStart(early);','''int u=sampleStart(early);
        if(e%4!=1&&!restart.empty())u=restart[gen()%restart.size()].first;''')
    sub('if(d.role>=10){','''if(d.step<0){
            bank[j].best=d.role;bank[j].hits+=min(6000,-d.step);bank[j].count+=7;continue;
        }
        if(d.role<2&&(d.step==11||d.step==21||d.step==29||d.step==38||d.step==52)){
            restart.emplace_back(j,d.step);bank[j].count+=46;
        }
        if(d.role>=10){''')
    sub('int i=sampleStart(reports||e%5!=1);','''int i=sampleStart(reports||e%5!=1);
        if(!reports&&!restart.empty()&&e%5!=1){
            auto x=restart[gen()%restart.size()];i=x.first;h=400-x.second;
        }''')
    sub('if(v.best>=0&&(vis[j]||v.count||v.hits))','if(v.best>=0&&(vis[j]||v.count||v.hits))')
    sub('if(!early&&randf()<.016f)a=gen()%5;','if(!early&&randf()<.025f)a=gen()%5;')
    (RAIL/'marginal29.cpp').write_text(p,encoding='utf8')
def key(m,name,n):
    return R27/'studies'/'chalk'/'base'/f'{m}-{name}.{n}'
def distributions(m,pool,size,temp,mix,alpha,conservative,fallout):
    board=np.asarray(initial(public()[m],127)['objects']).ravel()
    fixed=[i*26+{2:11,4:12,6:14,7:15,8:10}[int(q)]for i,q in enumerate(board) if q>1]
    assert len(board)==size
    blob=struct.pack('<iff',len(pool),temp,mix)
    freq=np.zeros((4*size,5,5,4,len(pool)),np.float32)
    for j,name in enumerate(pool):
        q=key(m,name,'npz')
        assert sha(tr.file(m,name))==read(q.with_suffix('.json'))['cfg']['peer']
        x=np.load(q)['tr'].reshape(-1,24)
        tile=(x[:,4]<=20)+2*(x[:,5]<=20)
        np.add.at(freq[...,j],(x[:,1],x[:,3]>>1,x[:,2]>>1,tile),1.)
        flat=tr.pad(tr.file(m,name),size).copy()
        A=flat[:size*26*96].reshape(-1,96)
        flat[size*26*96: size*26*96+96]+=A[fixed].sum(0)
        blob+=flat.tobytes()
    # Smoothed marginal likelihoods keep accidental rare states from collapsing the posterior.
    broad=freq.sum((2,3),keepdims=True)
    cell=broad.reshape(size,4,5,1,1,len(pool)).sum(axis=1,keepdims=True)
    cell=np.repeat(cell,4,axis=1).reshape(4*size,5,1,1,len(pool))
    med=freq.sum(axis=2,keepdims=True)
    def joint(a):return a/np.maximum(a.mean(-1,keepdims=True),.0001)
    prior=joint(3.+cell)
    broad=joint(7.*prior+broad)
    med=joint(8.*broad+med)
    posterior=joint(4.*med+freq)**.81
    posterior/=posterior.sum(-1,keepdims=True)
    assert np.isfinite(posterior).all()
    return blob+struct.pack('<fff',alpha,conservative,fallout)+posterior.astype('<f4').tobytes()
def work(a,m):
    budget(a.guard+int(a.cap/2400))
    dr=RAIL/a.out
    dr.mkdir(exist_ok=True)
    p=dr/f'm{m}'
    pool=ref.peers(m,'peak')
    assert not any(k.startswith('live64')for k in pool)
    inputs,ids=ref.rows(m,pool)
    if a.parent:
        extra=[]
        for tag in a.parent.split(','):
            f=RAIL/tag/f'm{m}.npz'
            if not f.exists():f=LIB/tag/f'm{m}.npz'
            if not f.exists():continue
            with np.load(f,allow_pickle=False) as pack:
                k=pack['keys'];cnt=pack['count'];actions=pack['actions']
                mask=(k<(1<<50))&(cnt>13)
                z=np.empty(mask.sum(),'u8,i4,i4')
                z['f0']=k[mask];z['f1']=-np.clip(cnt[mask]**.61,2,8000).astype('i');z['f2']=actions[mask]
                extra.append(z)
            ids.append((str(f.relative_to(TOP)),sha(f)))
        inputs=np.concatenate(extra+[inputs.view('u8,i4,i4')])
    items=a.items if a.items>=0 else (1 if m in (0,1,3,4) else 2)
    flags=a.flags if a.flags>=0 else (8 if m in (0,1,3) else 3)
    scale=[11.,13.3,13.4,19.,9.3,9.5,11.6,10.9,7.4,7.3][m]
    target=p.relative_to(RAIL)
    args=['marginal29.exe',str(target),a.cap,3,items,flags,a.gamma,a.fine,scale*a.rate,0,300,a.duration,a.depth,a.phases,a.role,a.trials,a.side,a.variant]
    rawboard=ref.board(m)
    w,h=map(int,rawboard.splitlines()[:2])
    blob=distributions(m,pool,w*h,a.temp,a.mix,a.alpha,a.lock,a.fallout)
    files=[Path(__file__),LIB/'learn28.cpp',LIB/'peernet28.hpp',RAIL/'marginal29.exe',RAIL/'marginal29.cpp',D26/'rail/counter24.cpp',D26/'rail/search.cpp']
    sig=dict(args=args,config=vars(a),source=memo(files),inputs=ids,actors=pool,board=inbytes(rawboard),weights=inbytes(blob))
    meta=p.with_suffix('.json')
    if meta.exists():
        assert read(meta)['setup']==json.loads(json.dumps(sig)) and read(meta)['digest']==sha(p.with_suffix('.npz'))
        return
    inputs.tofile(p.with_suffix('.init'));p.with_suffix('.peers').write_bytes(blob)
    print('starting',a.out,m,len(inputs),a.cap,flush=True)
    with p.with_suffix('.log').open('wb')as log:
        subprocess.run([str(RAIL/args[0]),*map(str,args[1:])],cwd=RAIL,check=True,input=rawboard,stdout=log,stderr=subprocess.STDOUT)
    raw=np.fromfile(p.with_suffix('.raw'),'u8,i4,i4')
    assert np.all(raw['f0'][1:]>raw['f0'][:-1])and raw['f1'].min()>=0 and raw['f1'].max()<6
    np.savez_compressed(p.with_suffix('.npz'),keys=raw['f0'],actions=raw['f1'].astype('u1'),count=raw['f2'])
    lines=p.with_suffix('.log').read_text().splitlines()
    save(meta,dict(setup=sig,digest=sha(p.with_suffix('.npz')),rows=len(raw),log=lines))
    print(a.out,m,lines[-4],lines[-1],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='generate':generate()
    else:
        ap=argparse.ArgumentParser()
        ap.add_argument('out');ap.add_argument('maps',nargs='+',type=int)
        for k,d in dict(cap=1200000,temp=.97,mix=.035,alpha=.85,lock=.002,fallout=.49,items=-1,flags=-1,gamma=.997,fine=.28,rate=.99,duration=138,depth=137,phases=4,role=0,trials=72000,guard=3290,side=0,variant=0,parent='').items():ap.add_argument('--'+k,type=type(d),default=d)
        a=ap.parse_args()
        for m in a.maps:work(a,m)

