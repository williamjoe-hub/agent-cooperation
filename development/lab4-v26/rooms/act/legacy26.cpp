// Public map 9. Frozen imitation actors were trained independently on earlier local experiments.
#include "../../../lab4-v24/rooms/flow.h"
extern "C" __declspec(dllexport) void openactors26(){
    flow::init("../../lab4-v24/multi/fit2",0,-1,0);
}
extern "C" int expert26(int k,int j,int t,int s,int q,int h,int g,int p,int r,const uint8_t*stock,float u,float noise){
    State z{};z.s[0]=s;z.s[1]=q;z.h[0]=h;z.h[1]=g;z.p[0]=p;z.p[1]=r;
    ownRole=1-j;
    int num=0;
    for(int c=0;c<63&&num<4;c++)if(stock[c]){
        z.items|=uint32_t(c+(stock[c]==5?128:0))<<(8*num);
        num++;
    }
    float a[6]={};
    flow::family=k/6;
    flow::probabilities(z,k%6,a,t);
    float mass=0;
    for(int i=0;i<6;i++)mass+=a[i];
    float x=u;
    for(int i=0;i<6;i++){
        x-=(1.f-noise)*a[i]/mass+(i<5?.2f*noise:0.f);
        if(x<=0.f)return i;
    }
    return 4;
}
