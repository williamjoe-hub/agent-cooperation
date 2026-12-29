from b26 import *
import subprocess
act=W/'act'
def make():
    fragment=r'''
struct Recall26{
    int cells[64]={}, repeats[64][64]={},last=-1;
    short used[64][64][6]={};
    int seen_action(const World&z,int i,int t,const Canto&m,int before,int cfg){
        int mode=cfg%10,window=cfg/10%10,flip=cfg/100%10,side=cfg/1000%10;
        int s=z.pose[i],q=z.pose[i^1],c=s/4,d=q/4;
        if(!m.empty){memset(this,0,sizeof(*this));last=-1;}
        int n=repeats[c][d]++, count=cells[c]++;
        int req[]={38,26,30,36,44,52,60,68,78,94};
        int act=before;
        bool gate=d==47||d==48||d==49||d==50||d==51;
        bool anchor=(m.memo.still[1]>=3);
        bool permit[]={true,n>=3,count>=4,m.memo.blocked>=3,m.memo.hold[1]>=24,n>=2&&m.memo.still[1]>=2,gate&&anchor,anchor,n>=2,n>=3&&m.memo.hold[1]>18};
        bool allow=permit[flip]&&m.empty>=req[window]&&before!=5;
        if(side==1)allow&=t%3==0;
        if(side==2)allow&=t%2==0;
        if(side==3)allow&=t%8<3;
        if(side==4)allow&=count>=3;
        if(side==5)allow&=used[c][d][before]>1;
        if(side==6)allow&=m.hold26()>=14;
        int best=999;
        if(allow&&mode){
            for(int a=0;a<5;a++){
                int e=adj[s][a]/4;
                if(e==c&&a!=4&&mode!=7)continue;
                int r=used[c][d][a]*6+cells[e]+(a==before?-2:0)+2*(e==last);
                if(mode==1)r+=e==d?2:e==c?3:0;
                if(mode==2)r+=e==d?-5:e==c?8:0;
                if(mode==3)r+=e==d?-17:e==c?8:0;
                if(mode==4)r+=e==d?-5:e==c?-10:0;
                if(mode==5)r+=e==d?11:e==c?-6:0;
                if(mode==6)r+=e==d?9:e==c?4:0;
                if(mode==7)r+=3*(e==c);
                if(mode==8)r+=e==d?5:((a+t/7)%4)*4;
                if(mode==9)r+=e==d?-2:e==c?5:2*(abs(e%9-d%9)+abs(e/9-d/9));
                if(r<best)best=r,act=a;
            }
        }
        last=c;
        used[c][d][act]++;
        return act;
    }
};
'''.replace('m.hold26()','m.memo.hold[0]')
    core=(act/'tray26.cpp').read_text().replace('#include "resume25.h"','')
    body=(act/'resume25.h').read_text()
    body=body.replace('        forkmemory mem;', '        Recall26 record;forkmemory mem;')
    body=body.replace('            float u=uniforms',r'''            if(t>=fork&&config>1){
                int alt=record.seen_action(z,i,t,mem,a,config);
                if(alt!=a)a=alt,pick=-1;
            }
            float u=uniforms''')
    (act/'cure26.cpp').write_text(core+fragment+body)
    args=['g++','-std=c++17','-O3','-ffast-math','-fno-strict-aliasing','-march=haswell','-static','-shared','act/cure26.cpp','-o','act/cure26.dll']
    subprocess.run(args,check=True)
    dest=act/'pad';dest.mkdir(exist_ok=True)
    shutil.copyfile(act/'pad_basilica.npz',dest/'net1.npz')
if __name__=='__main__':
    import shutil
    guard(4200);make()
