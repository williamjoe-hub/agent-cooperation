#include "arena14.h"
constexpr int NX=144;
struct Memory {
 int idle=0,held=0,stall=0,freeze=0,last=4,prior=4;
 float events=0,service=0;
 void update(const State&o,const State&z,int a){
    idle=o.s[1]/4==z.s[1]/4?idle+1:0;held=o.h[1]==z.h[1]?held+1:0;
    freeze=o.h[0]==z.h[0]?freeze+1:0;
    stall=o.s[0]/4==z.s[0]/4&&freeze?stall+1:0;
    events=events*.96f+(held==0);
    service=service*.98f+(o.h[1]==5&&z.h[1]==9);
    prior=last;last=a;
 }
};
struct Input{
 float x[NX],base[16];int moves[14];
 void build(const State&z,const Memory&r,int t){
    int s=z.s[0],q=z.s[1],x0=z.h[0],x1=z.h[1];
    int p=z.p[0],v=np==2?z.p[1]:24,lo=min(p,v),need=max(p-20,0)+(np==2?max(v-20,0):0);
    int busy=(p<=20)+(v<=20);
    int a=oReach[s],b=bReach[s],g=xReach[s],c=-1,d=-1,e=-1;
    int on=0,pl=0;
    for(uint32_t it=z.items;it;it>>=8){
        int f=it&127;if(reach[f][s]==INF)continue;
        int &key=it&128?d:c;
        if(key<0||reach[f][s]<reach[key][s])key=f;
        (it&128?pl:on)++;
    }
    if(x0==3||x0==5)for(int f:counters)if(get(z.items,f)==1&&reach[f][s]<INF&&(e<0||reach[f][s]<reach[e][s]))e=f;
    int target[8]={a,b,g,pots[0],np==2?pots[1]:-1,c,d,e};
    int j=0;auto put=[&](float w){x[j++]=w;};
    for(int hand:{x0,x1})for(int typ:{1,3,5,9})put(hand==typ);
    for(int u:{p,v}){
        for(int f:{0,21,22,23,24})put(u==f);
        put(u<=20);put(min(20,u)*.05f);put(u<=6);
    }
    put(need/6.f);put(busy*.5f);put(need==0);put(need==1);put(lo<=2);put(t>=370);put(min(40,400-t)*.025f);put(ownRole);
    for(int y:{s,q}){
        put((y/4%W)*.125f);put((y/4/W)*.125f);
        for(int a0=0;a0<4;a0++)put(y%4==a0);
    }
    put(isRing);put(on*.5f);put(pl*.5f);put(r.events*.25f);put(r.service*.5f);
    for(int value:{r.idle,r.held,r.stall,r.freeze})put(min(16,value)*.0625f);
    for(int i=0;i<6;i++)put(r.last==i);
    put(r.prior==r.last); // 60
    for(int f:target){
        put(f<0?0:min(16,reach[f][s])*.0625f);
        put(f<0?0:min(16,reach[f][q])*.0625f);
        put(f>=0&&reach[f][s]==1);
    }
    for(int f=0;f<2;f++){
        int y=pots[min(f,np-1)];
        put(pcost[y]*.1f);put(minX[y]*.1f);put(min(16,cost[b][y])*.0625f);
        put(min(16,cost[a][y])*.0625f);put(z.p[f]<=reach[b][s]+cost[b][y]);
        put(z.p[f]<=reach[y][s]);
    } // 96
    for(int i=0;i<4;i++){
        int w=nxt[s][i];
        put(w/4==s/4);put(w/4==q/4);
        for(int f:target)put(f>=0&&reach[f][w]<reach[f][s]);
    }
    for(int f:target)put(f>=0&&firstStep[f][s]==5);
    assert(j==NX);
    int f0=mate[s];
    for(int m=0;m<6;m++){moves[m]=m;base[m]=-3.4f;}
    base[4]=-2.8f;
    base[5]=-100;
    for(int m=0;m<4;m++){
        int v=nxt[s][m];
        if(v/4==q/4)base[m]=-6;
        if(v/4==s/4)base[m]=-100;
    }
    for(int l=0;l<8;l++){
        int f=target[l];
        int v=f>=0?firstStep[f][s]:4;
        float val=-100.f;
        if(f>=0){
            if(l==2&&x0==9)val=1;
            if(x0==1){
                if((l==0||l==5)&&(need||x1==5))
                    val=(need?0:-1.2f)+(l==5?.2f:0);
                if((l==1||l==6)&&busy)
                    val=(x1==5&&busy==1?-3.f:lo<=reach[f][s]+4?.25f:-1.6f)+(l==6?.25f:0);
            }
            if(l==3||l==4){
                int u=z.p[l-3];
                if(x0==3&&u>20)val=-1.2f*(u-21)-.14f*pcost[f]-.11f*reach[f][s];
                if(x0==3&&!need&&u==lo){val=-1.5f;if(v==5)v=4;}
                if(x0==5&&u<=20){val=-.11f*max(u+1,reach[f][s])-.08f*minX[f];if(v==5&&u)v=4;}
            }
            if(l==7&&(x0==3||x0==5)&&z.items<0x1000000u)
                val=((x0==3?need:busy)?-4.7f:-1.2f);
            if(v==5)val+=.85f;
            if(nxt[s][v]/4==q/4)val-=3.f;
        }
        moves[6+l]=v;
        base[6+l]=val;
    }
 }
};
inline float shapeValue(const State&z){
 float value=0;int left=0,cook=0;
 for(int j=0;j<np;j++){
    int p=z.p[j];
    if(p>20){value+=.174f*(23-p);left+=p-20;}
    else{value+=.538f+.005f*(20-p);cook++;}
 }
 for(int i=0;i<2;i++){
    int h=z.h[i],s=z.s[i];
    if(h==1)value-=.005f*min(12,cook?min(nearO[s],nearB[s]):nearO[s]);
    if(h==9)value+=.95f-.014f*nearX[s];
    if(h==3||h==5){
        int d=18;
        for(int j=0;j<np;j++)if((h==3)==(z.p[j]>20))d=min(d,reach[pots[j]][s]);
        value+=(h==3?.145f:.167f)-.009f*d;
    }
 }
 return value;
}
