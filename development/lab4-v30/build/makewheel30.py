"""Share the CUDA trainer and native validation harness. The Wheel actor, data and losses are independent."""
from pathlib import Path
P=Path(__file__).resolve().parent
def read(n):return (P/n).read_text('utf8')
def write(n,x):(P/n).write_text(x,'utf8')
s=read('wakegpu30.py').replace('1408','1024').replace('1312','16')
s=s.replace('(96,192),(192,)','(96,64),(64,)').replace('192,96,192','192,96,64').replace('(96,192)','(96,64)').replace('np.empty((n,192)','np.empty((n,64)')
s=s.replace("'junction30.h','strait30.h','wake30.h','wakeroll30.cu','wakegrad30.cu'","'wheel30.h','wheelroll30.cu','wheelgrad30.cu'")
s=s.replace('mem(mix.GEO)','mem(mix.GEO+2304)')
s=s[:s.index('            if greedy==2:')]+s[s.index('        continuation=[]'):]
s=s.replace('greedy in (0,2)','not greedy')
write('wheelgpu30.py',s)
s=read('wakeroll30.cu')
peer=s[s.index('constexpr int NN=96'):s.index('extern "C" __global__ void pier_advance')]
prefix=r'''using namespace pier;
using uintx=unsigned int;
struct Lane{Scene z;wheel::Trace past;};
struct Episode{int turn,own,mate,peer;float temperature;int seed;};
extern "C" __global__ void pier_start(Lane*lanes,const Episode*e,int n,int*info){
    int i=threadIdx.x+blockIdx.x*blockDim.x;if(i>=n)return;
    Lane cur{};cur.z.init(e[i].own,e[i].mate,e[i].turn);
    lanes[i]=cur;
    if(!i){info[0]=sizeof(Lane);info[1]=sizeof(Scene);info[2]=sizeof(Episode);}
}
extern "C" __global__ void pier_input(const int*g,Lane*lanes,float*features,float*prior,int n,int step,int span,int copies,int imitate){
    int i=threadIdx.x+blockIdx.x*blockDim.x;if(i>=n)return;
    if(span>0&&step%span==0&&i%copies)lanes[i]=lanes[i-i%copies];
    Lane &cur=lanes[i];
    cur.past.view(g,cur.z,features+i*1024,prior+i*16);
}
'''
write('wheelroll30.cu',prefix+peer+read('wheeladvance30.cu'))
s=read('wakegrad30.cu')
def kernel(n):return 'extern "C" __global__ void '+n
s=s[:s.index(kernel('learn_gradient'))].replace('1408','1024')+read('wheelderiv30.cu')+'\n'+s[s.index(kernel('learn_deriv')):]
write('wheelgrad30.cu',s)
s=read('wakehost30.cpp')
s=s[:s.index('#include "junction30.h"')]+'''#include "wheel30.h"
'''+s[s.index('struct Model30'):]
s=s.replace('1408','1024').replace('C[96][192],c[192]','C[96][64],c[64]').replace('u[96],y[192]','u[96],y[64]').replace('k<192;k++)y','k<64;k++)y')
s=s[:s.index('        float top=')]+'''        int code=wheel::best(y,h);
        if(fixed&&fixed>=4&&code==4&&h[4]<.01f){
            code=0;
            for(int j=1;j<4;j++)if(h[j]+y[j]>h[code]+y[code])code=j;
        }
        *motion=(int)h[8+code];return code;
'''+s[s.index('    }\n};\nPUBLIC void setup25'):]
s=s.replace('wake::Memory past{};past.begin(g,z);','wheel::Trace past{};')
s=s[:s.index('            z.macro=-1;int *cells=')]+'''
            past.view(g,z,x+n*1024,prior+n*16);
            int s=z.p[0],q=z.p[1],u=z.h[0],v=z.h[1];
            int a,d,r,h;
            z.tick(g,action[2*n],action[2*n+1],a,d,r,h);past.record(g,z,s,q,u,v);
'''+s[s.index('        }\n    }\n    return 0;\n}\nPUBLIC int replay30'):]
prefix=s.index('            else{',s.index('if(t<cut)'))
s=s[:prefix]+'''            else{
                float x[1024],h[16];past.view(g,z,x,h);
                int code=fn->choose(x,h,mix?z.stagnant:0,&a);
                z.macro=code;z.goal=(int)h[13];choices++;
            }
'''+s[s.index('            if(view){auto y=view',prefix):]
s=s[:s.index('            int fed,plated,sold,hit;past.watch')]+'''            int fed,plated,sold,hit;int s=z.p[0],q=z.p[1],u0=z.h[0],v0=z.h[1];
            z.tick(g,a,r,fed,plated,sold,hit);past.record(g,z,s,q,u0,v0);
'''+s[s.index('            B raw[2][NF]'):]
write('wheelhost30.cpp',s)
s=read('wakescore30.py').replace('wakegpu30','wheelgpu30').replace('wakehost30','wheelhost30')
s=s[:s.index('def evaluation(')]+'''from wheelboard30 import board as layout
'''
write('wheelscore30.py',s)
s=read('wakeverify30.py').replace('wakescore30','wheelscore30').replace('mix.local(k,geo)','geo')
write('wheelverify30.py',s)
s=read('fleet30.py').replace('wakescore30 as wake','wheelscore30 as wheel').replace('1408:wake','1024:wheel').replace('from pierboard30 import tr,layout','from pierboard30 import tr\nfrom wheelboard30 import board as layout')
assert '1024:wheel' in s
write('wheelfleet30.py',s)
