// Development only. Sample one locally trained teammate on a fixed CPU stream.
#include "prefix25.h"
PUBLIC int peek29(int q,int t,int j,int a,int b,int h,int g,int p,int r,unsigned long long s,float u) {
    World z{};
    z.pose[0]=a;z.pose[1]=b;z.hand[0]=h;z.hand[1]=g;
    z.stage[0]=p;z.stage[1]=r;
    while(s){int v=s&255;z.stock[v%82]=(v<82?3:v<164?5:9);s>>=8;}
    return peers[q].sample(z,t,1.f,j,u);
}
PUBLIC void setup25(){}

