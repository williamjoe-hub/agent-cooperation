"""Run fitted stochastic control on locally trained, independent partner networks."""
from railsolve27 import *
import train27 as tr,bench27
def peers(m,kind):
    train=[q for q in bench27.names('chalk',m)['ppo']if not q.startswith('live64-')]
    if kind=='peak':return train
    if kind=='mix':return train+tr.names(m,'rotary')[:4]
    if kind=='young':return ['live%d-64'%j for j in range(7)]
    if kind=='scratch':return tr.names(m,'raw')[2::3]
    if kind=='rotary':return tr.names(m,'rotary')[:9]
    if kind=='strong':return train[0::2]+train[0::2]
    return kind.split(',')
def run(a,m):
    root=rail/a.out;root.mkdir(exist_ok=True)
    p=root/f'm{m}'
    guard(a.guard+int(a.cap/2800))
    inputs,ids=rows(m,peers(m,'peak'))
    side=a.side;flags=a.flags;items=a.items
    if items==-1:items=1 if m in (0,1,3,4) else 2
    if flags==-1:flags=8 if m in (0,1,3) else 3
    scale=[10.9,12.6,13.3,15.5,11.2,9.6,11.,10.3,6.8,7.1][m]
    prefix=str(p.relative_to(ROOT))
    args=['build/rail/'+a.program+'.exe',prefix,a.cap,3,items,flags,a.gamma,a.fine,scale*a.rate,0,300,a.duration,a.depth,a.phases,a.role,a.trials,side,a.variant]
    profile=peers(m,a.pool)
    W,H=map(int,board(m).splitlines()[:2])
    b=struct.pack('<iff',len(profile),a.temp,a.mix)+b''.join(tr.pad(tr.file(m,n),W*H).tobytes()for n in profile)
    code={f.name:sha(f)for f in [rail/'peernet28.hpp',rail/(a.program+'.cpp'),rail/(a.program+'.exe'),D/'rail/counter24.cpp',D/'rail/search.cpp']}
    sig=dict(cmd=args,core=code,inputs=ids,board=hashlib.sha256(board(m)).hexdigest(),baseline=ANCHOR27,peers=profile,weights=hashlib.sha256(b).hexdigest())
    summary=p.with_suffix('.json')
    if summary.exists():
        result=read(summary)
        assert result['setup']==json.loads(json.dumps(sig))and result['digest']==sha(p.with_suffix('.npz'))
        return
    inputs.tofile(p.with_suffix('.init'))
    p.with_suffix('.peers').write_bytes(b)
    with p.with_suffix('.log').open('wb')as log:
        subprocess.run(list(map(str,args)),cwd=ROOT,check=True,input=board(m),stdout=log,stderr=subprocess.STDOUT)
    raw=np.fromfile(p.with_suffix('.raw'),'u8,i4,i4')
    assert np.all(raw['f0'][1:]>raw['f0'][:-1])
    assert (raw['f1']>=0).all() and (raw['f1']<=5).all()
    np.savez_compressed(p.with_suffix('.npz'),keys=raw['f0'],actions=raw['f1'].astype('u1'),count=raw['f2'])
    lines=p.with_suffix('.log').read_text().splitlines()
    save(summary,dict(setup=sig,digest=sha(p.with_suffix('.npz')),rows=len(raw),log=lines))
    print(a.out,m,lines[0],lines[-4],lines[-1],flush=True)
    for ext in ('.init','.peers','.raw'):
        p.with_suffix(ext).unlink()
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out');ap.add_argument('maps',nargs='+',type=int)
    for k,d in dict(program='learn28',cap=650000,pool='peak',temp=1.,mix=.06,items=-1,flags=-1,gamma=.996,fine=.34,rate=.98,duration=100,depth=84,phases=3,role=0,trials=24000,guard=3760,side=0,variant=0).items():
        ap.add_argument('--'+k,type=type(d),default=d)
    a=ap.parse_args()
    for m in a.maps:run(a,m)
