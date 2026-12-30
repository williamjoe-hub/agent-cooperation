"""Measured finite-horizon controller, built against stochastic training behavior."""
from setup30 import *
import argparse,subprocess
import solver29 as prior
def solve(a,m):
    target=HOME/'search'/a.name/f'm{m}'
    target.parent.mkdir(exist_ok=True,parents=True)
    assert not target.with_suffix('.npz').exists()
    budget(a.guard)
    x,inputs=prior.extras(m,a)
    programs=['tideway30.cpp','tideway30.exe','tideway30.py','maketideway30.py']
    board=prior.old.board(m)
    scale={7:12.48,9:10.94,4:13.48,5:11.,6:13.9,1:15.5}[m]
    files=[P/u for u in programs]+[D26/'rail/counter24.cpp',D26/'rail/search.cpp',BUILD/'solver29.py',OLDB/'distill27.py']
    args=[str(target.relative_to(HOME)),a.cap,a.kind,a.items,a.flags,a.gamma,a.fine,scale*a.rate,a.beam,a.width,a.duration,a.depth,a.phases,a.role,a.trials,a.side,0,a.loss,a.bias,a.tweak]
    desc=dict(source=memo(files),inputs=inputs,board=prior.inbytes(board),args=args)
    x.tofile(target.with_suffix('.init'))
    print('begin',a.name,m,len(x),a.cap,flush=True)
    with target.with_suffix('.log').open('wb')as stream:
        subprocess.run([str(P/'tideway30.exe'),*map(str,args)],input=board,cwd=HOME,stdout=stream,stderr=subprocess.STDOUT,check=True,creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW)
    raw=np.fromfile(target.with_suffix('.raw'),'u8,i4,i4')
    assert np.all(raw['f0'][1:]>raw['f0'][:-1]) and int(raw['f1'].min())>=0 and int(raw['f1'].max())<=5
    np.savez_compressed(target.with_suffix('.npz'),keys=raw['f0'],actions=raw['f1'].astype('u1'),count=raw['f2'])
    lines=target.with_suffix('.log').read_text().splitlines()
    save(target.with_suffix('.json'),dict(setup=desc,digest=sha(target.with_suffix('.npz')),rows=len(raw),log=lines))
    print(a.name,m,' '.join(lines[-4:]),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name');parser.add_argument('maps',type=int,nargs='+')
    for key,value in dict(cap=5400000,kind=12,items=3,flags=15,gamma=.9975,fine=.22,rate=.975,beam=3,width=780,duration=400,depth=160,phases=5,role=0,trials=165000,guard=5350,side=0,keep=29,loss=.33,bias=.375,tweak=0,minimum=17,parent='silver,pewter').items():
        parser.add_argument('--'+key,type=type(value),default=value)
    a=parser.parse_args()
    for m in a.maps:solve(a,m)

