// Learn a choice of stations for the two components of a separated kitchen.
#include "handoff17.h"
constexpr int NX=192;
struct Memory{
  int prev=0,still=0,peer=0,ready=0,idle=0;
  float deposits=0,serves=0;
  void update(const State&o,const State&z,int a){
    prev=a;
    still=o.h[0]==z.h[0]?still+1:0;
    peer=o.h[1]==z.h[1]?peer+1:0;
    ready=min(z.p[0],z.p[1])==0?ready+1:0;
    idle=z.s[1]/4==o.s[1]/4?idle+1:0;
    deposits=.96f*deposits+(o.h[1]==3&&z.h[1]==1);
    serves=.98f*serves+(o.h[1]==5&&z.h[1]!=5);
  }
};
struct Input{
 float x[NX],base[16];int action[16];
 void build(const State&z,const Memory&r,int t){
    int s=z.s[0],q=z.s[1],h=z.h[0],v=z.h[1],lo=min(z.p[0],z.p[1]);
    bool feed=feeder[s];
    int on=0,pl=0,need=0,busy=0;
    for(int f:bridges){on+=get(z.items,f)==3;pl+=get(z.items,f)==5;}
    for(int p:z.p){need+=max(p-20,0);busy+=p<=20;}
    int amount=6-need+on+((feed?v:h)==3)-3*(pl+((feed?v:h)==5));
    int j=0;auto put=[&](float a){x[j++]=a;};
    put(feed);put(ownRole);
    for(int u:{h,v})for(int typ:{1,3,5,9})put(u==typ);
    for(int u:z.p){
        for(int e:{0,21,22,23})put(u==e);
        put(u<=20);put(min(u,20)*.05f);put(u<=6);
    }
    put(on*.3333333f);put(pl*.5f);put(need/6.f);put(busy*.5f);
    put(amount*.16f);put(amount>=4);put(amount>=5);put(amount>=6);
    put(max(0,need-on-(v==3))*.25f);put(on>=need);put(lo==0);put(t>=363);
    put(min(40,400-t)*.025f);
    for(int u:{r.still,r.peer,r.ready,r.idle})put(min(25,u)*.04f);
    put(r.deposits*.3f);put(r.serves*.5f);
    for(int y:{s,q}){put((y/4%W)*.125f);put((y/4/W)*.125f);}
    for(int a=0;a<16;a++){base[a]=-100;action[a]=4;put(a==r.prev);}
    base[0]=-3.5f;
    auto add=[&](int i,int f,float b,bool wait=false){
      if(f<0||reach[f][s]>=INF)return;
      int m=firstStep[f][s];action[i]=wait&&m==5?4:m;base[i]=b;
    };
    for(int p:{pots[0],pots[1]}){
       put(pcost[p]*.08f);put(minX[p]*.1f);put(min(16,reach[p][s])*.0625f);put(min(16,reach[p][q])*.0625f);
    }
    int a=oReach[s],b=bReach[s],g=xReach[s];
    if(feed&&h==1){
       add(1,a,need>on?.2f:-1.f);add(2,b,(amount>=5||lo<=6)&&!pl?.4f:-1.7f);
    }
    if(h==9)add(3,g,1);
    for(int i=0;i<2;i++){
       int u=z.p[i],p=pots[i];
       if(h==3&&u>20)add(i+4,p,-.41f*(u-21)-.19f*reach[p][s]);
       if(h==5&&u<=20)add(i+4,p,-.21f*max(int(reach[p][s]),u),u);
       if(h==3&&!need)add(i+4,p,-2.f,true);
    }
    for(int l=0;l<7;l++){
      if(l>=bridges.size()){for(int n=0;n<14;n++)put(0);continue;}
      int c=bridges[l],u=get(z.items,c);
      int po=cost[c][pots[0]],p1=cost[c][pots[1]],ds=reach[c][s],dq=reach[c][q];
      put(1);put(u==1);put(u==3);put(u==5);put(ds*.08f);put(dq*.08f);put(ds==1);put(dq==1);
      put(po*.08f);put(p1*.08f);put(min(po,p1)*.08f);
      int dc=min(cost[c][onions[0]],cost[c][onions.back()]),db=cost[c][plates[0]];
      put(dc*.08f);put(db*.08f);put((c/W)*.125f);
      if(feed&&h!=1&&u==1&&z.items<0x1000000u)add(6+l,c,-.27f*ds-.21f*min(po,p1));
      else if(!feed&&h==1){
        if(u==3&&need)add(6+l,c,-.23f*ds-.11f*min(po,p1));
        else if(u==5&&busy)add(6+l,c,-.25f*ds+(lo<7?1.f:-.7f));
        else if(u==1&&v!=1)add(6+l,c,-2.9f-.22f*max(ds,dq),true);
      }
    }
    int c=-1,d=-1,e=-1;
    for(int f:counters)if(reach[f][s]<INF&&find(bridges.begin(),bridges.end(),f)==bridges.end()){
       int u=get(z.items,f);
       int &slot=u==1?c:u==3?d:e;
       if(slot<0||reach[f][s]<reach[slot][s])slot=f;
    }
    if((h==3||h==5)&&z.items<0x1000000u)add(13,c,-4.0f);
    if(h==1){add(14,d,-1.f);add(15,e,-1.f);}
    for(int f:{a,b,g,c,d,e}){put(f>=0);put(f<0?0:reach[f][s]*.08f);}
    assert(j<=NX);
    while(j<NX)put(0.f);
 }
};
inline float shapeValue(const State&z){
 float x=0;
 for(int u:z.p)x+=u>20?.175f*(23-u):.56f+.006f*(20-u);
 for(int i=0;i<2;i++){
    int h=z.h[i];
    if(h==9)x+=.935f-.01f*nearX[z.s[i]];
    if(h==3||h==5)x+=feeder[z.s[i]]?.048f:.141f;
 }
 for(int c:bridges)if(get(z.items,c)!=1)x+=.084f;
 return x;
}

