"""Value iteration on the joint occupancy graph under a mixture of visible greedy styles."""
from bistrogen26 import *
WORK=W/'act'/'deli'
WORK.mkdir(exist_ok=True)
FROM=W/'act'/'bistro'
def make():
    p=(FROM/'flow.h').read_text()
    p=p.replace('if(basic(z,style)==a)break;', 'if(basic(z,style)==a)break;')
    p=p.replace('int style=model==-1?0:model==-2?1:2;',r'''int style=model==-1?0:model==-2?1:model==-4?2:0;''')
    p=p.replace('int a=basic(z,style);',r'''int a=basic(z,style);
        int b=model==-7?basic(z,1):a,d=model==-7?basic(z,2):a;''')
    p=p.replace('if(basic(z,style)==a)break;',r'''if(basic(z,style)==a && (model!=-7 || (basic(z,1)==b && basic(z,2)==d)))break;''')
    (WORK/'flow.h').write_text(p)
    q=(FROM/'bistro.cpp').read_text()
    q=q.replace('if(!v.visits&&!v.demo&&!v.used&&v.key>>30)continue;','')
    q=q.replace('j<94000','j<220000')
    q=q.replace('int ratio[4]={38,59,81,100}','int ratio[4]={38,58,79,100}')
    q=q.replace('if(j>=30000&&randf()<.017f)','if(j>=180000&&randf()<.013f)')
    q=q.replace('v.visits+scale*v.demo','v.visits+scale*sqrtf(float(v.demo)*16.f)')
    q=q.replace('pass==3?164:96','pass==3?164:92')
    q=q.replace('25000:7700','35000:10000')
    (WORK/'deli.cpp').write_text(q)
    cmd=['g++','-std=c++17','-O3','-ffast-math','-fno-strict-aliasing','-march=haswell','-static','deli.cpp','-o','deli.exe']
    subprocess.run(cmd,cwd=WORK,check=True)
def fit(name,cap=1830000,h=118):
    guard(4200)
    idx=['cool','bring','soft','joint'].index(name)
    prior=['../bistro/'+n+'.data:2'for n in ('cool','bring','soft') if name=='joint'or name==n]
    prior += ['../bistro/roll'+str(s)+'.bin' for s in range(3)if idx==3 or s==idx]
    base='../../../../lab4-v24'
    args=[str(WORK/'deli.exe'),base+'/multi/fit2',name,'4',str((1,2,4,7)[idx]),'0',str(cap),'0',str(h),'11.1','.998','.33','.000',str(1864917+idx*1153),*prior]
    tic=time.perf_counter()
    print('train',args,flush=True)
    with (WORK/f'{name}.log').open('w')as f:subprocess.run(args,cwd=WORK,stdout=f,check=True)
    print(name,(WORK/f'{name}.log').read_text().splitlines()[-6:],flush=True)
    save(WORK/f'{name}.json',dict(elapsed=time.perf_counter()-tic,args=args,source=sha(WORK/'deli.cpp'),model=sha(WORK/'flow.h')))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('styles',nargs='+');p.add_argument('--depth',type=int,default=118);p.add_argument('--cap',type=int,default=1830000)
    cfg=p.parse_args();guard(4200);make()
    for name in cfg.styles:fit(name,cfg.cap,cfg.depth)
