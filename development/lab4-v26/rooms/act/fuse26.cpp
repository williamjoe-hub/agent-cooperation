#include "port26.cpp"
using forkmemory=Canto;
static int combine26(const Canto&m,const World&z,int i,int t,int family,int cfg){
    int a=cfg%10,d=cfg/10%10,b=cfg/100%10,c=cfg/1000%10;
    int model=family;
    const auto cnt=m.memo.total[1];
    int offer=m.got[1][0],load=int(cnt[2]),sale=int(cnt[4]),plate=int(cnt[3]),saucer=int(cnt[1]),onion=int(cnt[0]);
    bool ready=plate>0 || sale>0;
    int still=m.memo.still[1],hold=m.memo.hold[1];
    bool pan=z.hand[1-i]==5&&z.pose[1-i]/4%9>4;
    bool cooperative=ready || load>=2;
    const bool ascend[]={false,ready,cooperative,ready||pan,cooperative||pan,ready||load>0,plate>=2,load>0,load>=2,ready&&hold<45};
    const bool stepdown[]={false,!ready&&t>=85,!cooperative&&t>=69,!ready&&hold>=40,!ready&&still>=11&&!pan,!ready&&m.empty>32,!ready&&t>=57,!cooperative&&hold>=24,hold>=60&&!pan,!ready&&!pan&&t>=40&&hold>=16};
    const bool join[]={false,offer>0,offer>1,load>=2,offer&&load,offer&&ready,offer>1&&load>=2,load>=3&&ready,offer&&hold<32,load>0};
    if(model==1&&ascend[a])model=0;
    if(model==0&&stepdown[d])model=1;
    if(join[b])model=2;
    if(c==1&&t>=334)model=1;
    if(c==2&&t>=350)model=0;
    if(c==3&&t>=340)model=2;
    if(c==4&&m.memo.blocked>=2)model=1;
    if(c==5&&m.memo.blocked>=2)model=0;
    if(c==6&&m.memo.blocked>=2)model=2;
    if(c==7&&m.empty>35)model=1;
    return model;
}
#include "resumefuse.h"
