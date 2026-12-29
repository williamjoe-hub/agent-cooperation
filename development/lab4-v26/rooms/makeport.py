from pathlib import Path
s=Path('act/canto25.cpp').read_text().replace('NIN=336,NA=18','NIN=368,NA=18')
s=s.replace('target[2]=near25','target[1]=14;intent[1]=z.stock[14];\n        target[2]=near25')
s=s[:s.index('            if(a<2&&hand==1)')]+r'''            int col=s/4%9,y=s/4/9,qc=q/4%9;
            bool left=col<=2;
            int want=max(z.stage[1]-20,0);
            if(a==0&&hand==1)x=3.55f-.21f*d-1.45f*(!need)-1.2f*(need==1&&mate==3);
            if(a==1&&!u&&hand==3&&col==4)x=1.1f-.2f*d+.95f*(mate==1&&qc>=6);
            if(a==2&&hand==1)x=(l<=20?(l<=12?4.35f:3.1f):-1.15f)-.23f*d-(mate==5?1.6f:0.f);
            if((a==3||a==4)&&hand==u){
                int v=z.stage[a-3];
                x=u==3?5.f-(v-21)*.55f-.21f*d:6.2f-max(v,d)*.25f;
                if(a==4&&u==3)x+=.84f;
            }
            if(a==5&&hand==9)x=7.f;
            if(a>=6&&a<=9){
                if(hand==3&&left&&!u&&load<3)x=3.35f-.29f*d+.72f*(want>load+1)+.4f*(a==6||a==8)-.6f*load;
                if(hand==1&&u==3&&!left&&need)x=4.45f-.27f*d+.87f*(want>0);
                if(hand==1&&u==5&&busy)x=3.8f-.31f*d;
                if(hand==1&&u==9)x=6.8f-.28f*d;
            }
            if(a==10&&(hand==3||hand==5))x=(hand==3?(need?-3.5f:-.2f):(busy?-3.3f:2.f))-.4f*d;
            if(a==11&&hand==1&&u&&(!left||u!=3||c%9!=3))x=(u==9?7.5f:u==5?(busy&&mate!=5?4.3f:-2.f):need?3.6f:-2.2f)-.31f*d;
            if(x>-20.f&&hit)x-=.8f;
'''+s[s.index('            h[a]=x;'):]
s=s.replace('if(option>=6&&intent','if((option>=6||option==1)&&intent')
s=s.replace('bool fight=near||memo.blocked||memo.jam||empty>20;','bool fight=near||memo.blocked||memo.jam||empty>27;')
s=s.replace('        return used;','''        for(int b=0;b<2;b++){
            int cell=z.pose[b^i]/4,xx=cell%9;
            for(int c:{10,11,19,31,33,52,16,49})add(cell==c);
            add(xx<=2);add(xx>=6);add(cell>=46);add(xx==4);
            add(memo.total[b][2]>0);add(memo.total[b][4]>0);add(memo.total[b][4]>1);
            add(memo.total[b][5]>.9f);
        }
        return used;''')
s=s.replace('if(hop&&jam&&b.d==90){','''if(hop&&jam&&b.d==90&&obst<=3)return r.first;
    if(hop&&jam&&b.d==90){''')
Path('act/port26.cpp').write_text(s)
Path('act/forkport.cpp').write_text('''#include "port26.cpp"
using forkmemory=Canto;
#include "resume25.h"
''')
s=Path('train26.py').read_text()
s=s.replace("    return {'ppo':ppo",'''    if group=='port':
        return ppo+ppo+indset+pg+warmset
    if group=='dock':
        return pg+warmset+warmset+ppo[:4]+raw[::6]
    if group=='cross':
        return ppo+indset+ppo[2::4]
    return {'ppo':ppo''')
Path('porttrain26.py').write_text(s.replace("W/'train26.py'","W/'porttrain26.py'"))

