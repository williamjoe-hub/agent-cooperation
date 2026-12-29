"""Offline joint schedule discovery. Test every exported plan against the step simulator."""
from pathlib import Path
import sys,os,time,subprocess,json,random,itertools
D=Path(__file__).resolve().parent;R=D.parent;C=D/'cycles'
sys.path.insert(0,str(R/'base'))
from dynamics import initial,step
from core import kitchen
maps=json.loads((R/'public-maps.json').read_bytes())
SHELVES={0:[7],1:[12],2:[7,12,17],3:[],4:[18,19,20,21],5:[],6:[16,17,18,23,24,25,30,31],7:[31,40,49],8:[13,22,31,40,49,58,67],9:[12,21,30,14,23,41]}
def config(m,which=0):
    if m==0:return [1,3,17]
    if m==6:return [17,18,23,24,25,30]
    if m==9:
        if which==1:return [12,21,30,14]
        if which==2:return [12,21,30,14,23]
        if which==3:return [12,21,30,39,14,23,41]
    if m==7 and which==1:return [40,49]
    if m==4 and which==1:return [19,20]
    return SHELVES[m]
def poses(k,items,m,setting):
    def face(xs):
        return [s for s in k.moves if s//4+(-k.w,k.w,1,-1)[s%4] in xs]
    for a in face(k.onions):
        for b in face(k.onions+k.plates+tuple(items)):
            if a//4==b//4:continue
            if m==9 and b//4%9!=4:continue
            if m in [2,3,8] and b//4%k.w<k.w//2 and m!=3:continue
            yield a,b
            yield b,a
    if setting:
        for a,b in itertools.permutations(k.floor,2):
            if m==9 and ((a%9<=2)==(b%9<=2)):continue
            if m==8 and ((a%9<=3)==(b%9<=3)):continue
            yield a*4,b*4
def check(m,val):
    k=kitchen(initial(maps[m],0));score,t,a,b,path=val.split()
    z=(int(a),int(b),1,1,(23,)*len(k.pots),())
    totals=[]
    for stepid in range(int(t)):
        z,r=step(k,z,int(path[2*stepid]),int(path[2*stepid+1]))
        totals.extend([stepid+1]*r)
    assert len(totals)==int(score)and totals[-1]==int(t),(m,len(totals),t,score)
    return totals
def params(seed,m=0):
    if seed==0:return [.18,.14,.105,.066,.017,.102,.012,.068,0]
    if seed==1:return [.183,.142,.128,.07,.024,.1,.013,.031,-.002]
    rng=random.Random(seed)
    r=rng.uniform;drop=r(.159,.214)
    return [drop,r(.086,.176),r(.093,.15),r(.022,.087),r(.004,.042),r(.066,.14),r(.007,.02),r(.025,.175),r(-.005,.004)]
def run(m,width,seed,flags=1,cab=0,horizon=425,starts=None,prefix='v',value=None):
    from price24 import prices
    target=[15,19,19,27,17,13,17,15,12,14][m]
    spec=maps[m];g=spec['grid']
    k=kitchen(initial(spec,1));items=config(m,cab)
    if starts is None:starts=list(poses(k,items,m,False))
    assert all(g[x//k.w][x%k.w]=='W' for x in items),items
    if value is not None:pr,f1,f2=value
    else:
        r=random.Random(seed).uniform
        pr=(r(-.5,5),0,r(-.4,2.2),r(-.4,2.3),r(.0,.75),r(-1.,1.),r(-.12,.28),r(.12,3.),0.)
        f1=0;f2=r(7.,29.)
        if m in (1,5,6,9):f1,f2=f2,f1
    
    x=' '.join(map(str,[k.w,len(g),*(''.join(z).replace(' ','.') for z in g),width,m,target,horizon,seed,flags,cab,len(items),*items,len(starts),*(x for t in starts for x in t),*pr]))
    x+=' '+prices(m,cab,f1,f2)+'\n'
    path=C/f'{prefix}_{m}_{seed}_{width}_{flags}_{cab}'
    path=path.with_suffix('.txt')
    path.write_bytes(b'')
    proc=subprocess.run([str(D/os.getenv('EVENT24','priced24.exe')),str(path.relative_to(R))],input=x.encode(),capture_output=True,cwd=R)
    if proc.returncode:raise ValueError((proc.returncode,proc.stdout[-140:],proc.stderr[-300:]))
    data=path.read_text().splitlines()
    best=check(m,data[-1]) if data else []
    print(path.stem,'completed',len(best),best[-1:]or None,proc.stdout.decode().split('@')[-1],flush=True)
    return best

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('maps',type=int,nargs='+');p.add_argument('-w',type=int,default=1200)
    p.add_argument('-s',type=int,nargs='+',default=[0]);p.add_argument('-f',type=int,nargs='+',default=[11]);p.add_argument('-c',type=int,nargs='+',default=[0])
    p.add_argument('-t',type=int,default=406)
    q=p.parse_args()
    for s,m,f,c in itertools.product(q.s,q.maps,q.f,q.c):
        run(m,q.w,s,f,c,q.t,prefix='dual')
