"""Compile the training-only adaptive reset engine for each selected option family."""
from lab25 import *
import subprocess
src=D/'act'
hdr=(src/'partner.h').read_text()
before=r"""
        // Play the current policy to a random point or the first real stall.
        // The observation history is retained. Only the continuation is updated.
        if(!greedy && rand25()<.84f){
            int limit=22+rg()%218;
            int no_event=0,no_move=0,bumps=0,bad_count=0;
            while(t<limit){
                int at=t;
                float x[NX+8],h[NA];
                int d=m.features(all[0],i,t,x,h);
                if(d>NX)return -d;
                fill(x+d,x+NX,0.f);
                int opt=fn->choose(x,h,rand25(),rand25()<.86f);
                bool stuck=false;
                while(t<limit){
                    World z=all[0];int a=m.action(z,i,t,opt,t-at);
                    if(a<0){if(t>at)break;else a=4;}
                    B acts[2],raw[2][NF];
                    if(rand25() < .008f)a=rg()%5;
                    acts[i]=a;
                    acts[1-i]=q>=0?peers[q].sample(z,t,temps[j],1-i,rand25()):m.partner(z,1-i,t,-q);
                    move24(acts,raw[0]);t++;m.note(z,all[0],i,a,t);
                    bool task=false;
                    for(auto&vec:raw)task|=vec[2]||vec[4]||vec[5];
                    no_event=task?0:no_event+1;
                    no_move=all[0].pose[1-i]/4==z.pose[1-i]/4?no_move+1:0;
                    bumps=raw[i][8]?bumps+1:0;
                    if(t>=13&&(no_event>=24||no_move>=11||bumps>=3)){
                        bad_count++;
                        if(rand25()<.43f||(no_event>42&&bad_count>=6)){stuck=true;break;}
                    }
                    if(m.interrupt(z,all[0],i,a,t-at,opt))break;
                }
                if(stuck)break;
            }
        }
"""
hdr=hdr.replace('        while(t<400){\n            float *f=',before+'        while(t<400){\n            float *f=')
assert 'Play the current policy'in hdr
(src/'rerun26.h').write_text(hdr,encoding='utf8')
for n in sys.argv[1:]:
    cpp=(src/(n+'.cpp')).read_text()
    if n=='vigil26':
        alt=(src/'canto25.cpp').read_text().replace('partner.h','rerun26.h')
        (src/'refresh26.h').write_text(alt,encoding='utf8')
        inner=(src/'skills26.h').read_text().replace('canto25.cpp','refresh26.h').replace('partner.h','rerun26.h')
        (src/'alt26.h').write_text(inner,encoding='utf8')
        cpp=cpp.replace('skills26.h','alt26.h').replace('canto25.cpp','refresh26.h').replace('partner.h','rerun26.h')
    else:cpp=cpp.replace('partner.h','rerun26.h')
    p=src/('reset'+n+'.cpp')
    p.write_text(cpp,encoding='utf8')
    subprocess.run(['g++','-std=c++17','-O3','-ffast-math','-fno-strict-aliasing','-march=haswell','-shared','-static',str(p.relative_to(R)),'-o',str(p.with_suffix('.dll').relative_to(R))],check=True)
    print('built',n,flush=True)

