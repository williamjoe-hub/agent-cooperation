#include "port26.cpp"
using forkmemory=Canto;
static int combine26(const Canto&m,const World&z,int i,int t,int family,int cfg){
    int x=cfg%10,y=cfg/10%10,d=cfg/100%10,alt=cfg/1000%10;
    const auto cnt=m.memo.total[1];
    int got=m.got[1][0],load=int(cnt[2]),sale=int(cnt[4]),plate=int(cnt[3]),saucer=int(cnt[1]),onion=int(cnt[0]);
    int still=m.memo.still[1],hold=m.memo.hold[1],cell=z.pose[1-i]/4;
    bool lane=cell>=46&&cell<=52,west=cell%9<=2,east=cell%9>=6;
    bool pan=z.hand[1-i]==5&&east;
    bool ready=plate>0||sale>0,cooperate=ready||load>=2;
    bool cook=load>=2||ready||got>=1;
    bool worth=load>0&&saucer>0;
    bool advanced[]={false,ready,cooperate,ready||pan,plate>=2,ready&&load>=2,load>0,plate>=1&&hold<46,load>=4&&hold<46,sale>0&&load>=3};
    bool risky[]={false,!ready&&t>=100,!cooperate&&t>=76,!ready&&hold>=40,!ready&&still>=12,!ready&&m.empty>32,!ready&&hold>=60,!cooperate&&hold>=52,hold>=66&&!pan,!cooperate&&m.empty>60};
    bool change[]={false,load==0&&!ready,load<2&&!ready,!ready,hold>=26,m.empty>=31,t>=335,t<95,t<160,t>=144};
    int model=family;
    if(model==1&&advanced[x])model=2;
    if(model==0&&risky[y])model=1;
    if(model==0&&change[d])model=2;
    if(alt==1&&m.empty>35)model=2;
    if(alt==2&&m.empty>35)model=1;
    if(alt==3&&m.memo.blocked>=3)model=2;
    if(alt==4&&m.memo.blocked>=3)model=1;
    if(alt==5&&m.memo.still[1]>32)model=2;
    if(alt==6&&t>=344)model=1;
    if(alt==7&&t>=355)model=2;
    return model;
}
#include "resumefuse.h"
