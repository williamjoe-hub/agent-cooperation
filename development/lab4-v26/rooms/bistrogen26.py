from b26 import *
import subprocess
from probe26 import path,get as trace
from tureen24 import state_key
from collections import Counter
OLD=W.parents[1]/'lab4-v24'/'rooms'
WORK=W/'act/bistro';WORK.mkdir(exist_ok=True)
def code():
    s=(OLD/'flow.h').read_text().replace('../multi/repro/','../../../../lab4-v24/multi/repro/')
    s=s.replace('    if(normalize)z.s[1]=compressed[z.s[1]];',r'''    if(normalize)z.s[1]=compressed[z.s[1]];
    // For movement, all facings that predict the same teammate step are equivalent.
    // Keep the exact facing on interactions and when the leading path is blocked.
    if(family==4){
        int style=model==-1?0:model==-2?1:2;
        int a=basic(z,style);
        if(0<=a&&a<4){
            int s=z.s[1];
            for(int j=4*(s/4);j<=s;j++){
                z.s[1]=uint16_t(j);
                if(basic(z,style)==a)break;
            }
        }
    }''')
    (WORK/'flow.h').write_text(s)
    s=(OLD/'cellar.cpp').read_text().replace('namespace cellar {',r'''
#ifdef _WIN32
struct Commit26 {unsigned long length,load;unsigned long long total,free,commit,allowance,va,freeva,ext;};
extern "C" __declspec(dllimport) int __stdcall GlobalMemoryStatusEx(Commit26*);
extern "C" __declspec(dllimport) void __stdcall Sleep(unsigned long);
#endif
static void allowance26() {
#ifdef _WIN32
    Commit26 m{};m.length=sizeof m;
    while(GlobalMemoryStatusEx(&m) && m.allowance<(4200ULL<<20))Sleep(7000);
#endif
}
namespace cellar {''')
    s=s.replace('        n.demo=max<int>(n.demo,min(500u,row.visits));n.play=row.action;',r'''        if(row.visits>=n.demo||n.play<0)n.play=row.action;
        n.demo=max<int>(n.demo,min(500u,row.visits));''')
    s=s.replace('    for(int t=1;t<=ticks;t++){','    for(int t=1;t<=ticks;t++){\n        if((t&15)==1)allowance26();')
    s=s.replace('    for(int t=1;t<=H;t++){','    for(int t=1;t<=H;t++){\n        if((t&15)==1)allowance26();')
    s=s.replace('        expand(max<int>', '        allowance26();\n        expand(max<int>')
    s=s.replace('    compile(true);', '    allowance26();compile(true);')
    s=s.replace('    compile(false);','    allowance26();compile(false);')
    s=s.replace('if(pass<3)posterior','if(pass<3)posterior')
    s=s.replace('solve(pass==3?144:80);','solve(pass==3?164:96);')
    s=s.replace('int ratio[4]={34,57,79,100}','int ratio[4]={38,59,81,100}')
    s=s.replace('pass==3?22000:6300','pass==3?25000:7700').replace('j<62000','j<94000')
    (WORK/'bistro.cpp').write_text(s)
def teacher(style):
    k=kitchen(initial(public()[9],19));rows=defaultdict(Counter)
    peer=RULES[style]
    x=trace('base',9,peer,'dev')
    for episode in x:
        for t,row in enumerate(episode):
            q=list(map(int,row));stock=tuple((c%82,3 if c<=81 else 5 if c<=163 else 9)for c in q[20:24]if c>0)
            z=(q[0],q[1],q[2],q[3],(q[4],q[5]),stock)
            c=state_key(k,z,0,'cool')
            if c is not None:rows[c][q[6]]+=1+int(t<32)
    ex=[(k,act,min(500,10*n))for k,d in rows.items()for act,n in d.most_common(1)]
    np.array(ex,dtype='u8,u4,u4').tofile(WORK/f'roll{style}.bin')
def train(style,cap,depth):
    guard(4200)
    label=('cool','bring','soft')[style]
    teacher(style)
    old='truss'if style==1 else'grill'
    base='../../../../lab4-v24'
    args=[str(WORK/'bistro.exe'),base+'/multi/fit2',label,'4',str(1<<style),'0',str(cap),'0',str(depth),'11.1','.997','.38','.000',str(629917+style*1153),base+'/rooms/'+old+'.data:1',f'roll{style}.bin']
    tic=time.perf_counter()
    print('train',args,flush=True)
    with (WORK/f'{label}.log').open('w')as f:subprocess.run(args,cwd=WORK,stdout=f,check=True)
    print(label,(WORK/f'{label}.log').read_text().splitlines()[-6:],flush=True)
    save(WORK/f'{label}.json',dict(elapsed=time.perf_counter()-tic,args=args,source=sha(WORK/'bistro.cpp'),model=sha(WORK/'flow.h'),basis=sha(OLD/(old+'.data'))))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('styles',type=int,nargs='+');p.add_argument('--depth',type=int,default=118);p.add_argument('--cap',type=int,default=1720000)
    args=p.parse_args();guard(4200);code()
    cmd=['g++','-std=c++17','-O3','-ffast-math','-fno-strict-aliasing','-march=haswell','-static','bistro.cpp','-o','bistro.exe']
    subprocess.run(cmd,cwd=WORK,check=True)
    for s in args.styles:train(s,args.cap,args.depth)

