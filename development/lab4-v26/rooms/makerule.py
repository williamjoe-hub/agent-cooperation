from pathlib import Path
s=Path('act/canto25.cpp').read_text()
s=s.replace('#include "partner.h"','#include "partner.h"\n#include "exact26.h"')
s=s.replace('target[2]=near25','target[1]=14;intent[1]=z.stock[14];\n        target[2]=near25')
s=s[:s.index('            if(a<2&&hand==1)')]+r'''            int col=s/4%9, qcol=q/4%9;
            bool left=col<=2;
            if(a==0&&hand==1)x=3.0f-.22f*d;
            if(a==1&&!u&&hand==3&&col<=4)x=3.9f-.19f*d-(z.stage[0]<=20?2.1f:0.f);
            if(a==2&&hand==1&&l<=20&&mate!=5)x=(t>342?3.3f:.05f)-.23f*d;
            if((a==3||a==4)&&hand==u){
                int v=z.stage[a-3];
                x=u==3?4.2f-(v-21)*.53f-.23f*d:5.5f-max(v,d)*.27f;
            }
            if(a==5&&hand==9)x=6.f;
            if(a>=6&&a<=9){
                if(hand==3&&left&&!u)x=4.45f-.36f*d-.34f*load;
                if(hand==1&&u==3&&!left&&need)x=4.1f-.34f*d;
            }
            if(a==10&&(hand==3||hand==5))x=(hand==3?(need?-3.f:-1.f):(busy?-3.f:2.f))-.4f*d;
            if(a==11&&hand==1&&u&&(!left||u!=3||c%9!=3))x=(u==9?6.7f:u==5?(busy&&mate!=5?2.5f:-2.f):need?1.4f:-1.f)-.35f*d;
            if(x>-20.f&&hit)x-=.72f;
'''+s[s.index('            h[a]=x;'):]
s=s.replace('if(option>=6&&intent','if((option>=6||option==1)&&intent')
s=s[:s.index('    int partner(')]+'''    int partner(const World&z,int j,int t,int k){return partner26(z,j,k);}
};
EXEC25(NIN,80,48,NA,16,Canto)
'''
Path('act/rule26.cpp').write_text(s)
Path('act/forkrule.cpp').write_text('''#include "rule26.cpp"
using forkmemory=Canto;
#include "resumerule.h"
''')
s=Path('act/resume25.h').read_text()
s=s.replace('int r=peers[k].sample(z,t,1.f,j,u);','''int r=greedy26(z,j,k);
            if(t>=fork){
                int policy=k;
                float noise=k==0?.05f:k==1?.035f:.025f;
                float p=r==-2?.15f:r==-1?(k==2?.1f:.25f):0.f;
                float v=noise+(1.f-noise)*p;
                r=u<v?min(4,int(u*5.f/v)):r<0?4:r;
            }else if(r<0)r=4;''')
Path('act/resumerule.h').write_text(s)
p=Path('train26.py')
s=p.read_text().replace('partner=np.arange(n,dtype=\'i\')%N;temps[:]=1.',"""partner=np.arange(n,dtype='i')%N if cfg.script<.99 else -(np.arange(n,dtype='i')%6+1);temps[:]=1.""")
p.write_text(s)

