#include "arena14.h"
constexpr int NX=256;
struct Memory {
#include "recall.inc"
 int idle=0,held=0,stall=0,freeze=0,last=4,prior=4;
 float events=0,service=0;
 void update(const State&o,const State&z,int a){
    observe(o,z,a);
    idle=o.s[1]/4==z.s[1]/4?idle+1:0;held=o.h[1]==z.h[1]?held+1:0;
    freeze=o.h[0]==z.h[0]?freeze+1:0;
    stall=o.s[0]/4==z.s[0]/4&&freeze?stall+1:0;
    events=events*.96f+(held==0);
    service=service*.98f+(o.h[1]==5&&z.h[1]==9);
    prior=last;last=a;
 }
};
struct Input{
 float x[NX],base[8];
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
    // Predict the routes of a reference style using the visible pose, never the peer action.
    int prevStyle=style;
    State sim=z;style=0;
    for(int l=0;l<3;l++){
        int m=intent(sim); if(m<0)m=4;
        int cell=nxt[sim.s[1]][m]/4;
        for(int j=0;j<6;j++)put(j==m);
        for(int j=0;j<4;j++)put(nxt[s][j]/4==cell);
        dyn(sim,4,m);
    }
    style=prevStyle;
    for(int po: pots){
        put(reach[po][s]<reach[po][q]);put(reach[po][s]==reach[po][q]);
    }
    if(np==1){put(0);put(0);}
    // Relay over a wall only where it shortens onion travel.
    int mid=-1,best=9999,offset=0,tail=0;
    for(int f:counters){
        if(faces[f].size()<2||get(z.items,f)!=1)continue;
        for(int l=0;l<np;l++){
            int po=pots[l],ds=reach[f][s],dq=reach[f][q];
            int gain=reach[po][s]-ds-cost[f][po];
            if(gain<1||z.p[l]<=20)continue;
            int price=3*max(ds,dq)+2*ds+4*cost[f][po]+(z.p[l]-21)*4;
            if(price<best){best=price;mid=f;offset=gain;tail=cost[f][po];}
        }
    }
    for(int u=0;u<6;u++)put(mid>=0&&firstStep[mid][s]==u);
    put(mid>=0);put(mid>=0&&reach[mid][s]<=2);put(mid>=0&&reach[mid][q]<=5);
    put(mid<0?0:reach[mid][s]*.0625f); put(mid<0?0:reach[mid][q]*.0625f);
    put(offset*.125f);put(tail*.125f);put(on+(x1==3)>=need);

#include "context.inc"
    assert(j==NX);
    int f0=mate[s];
    for(int m=0;m<6;m++)base[m]=-3.8f;
    auto bump=[&](int f,float val,bool wait=false){
        if(f<0||reach[f][s]>=INF)return;
        int u=firstStep[f][s];
        if(wait&&u==5)u=4;
        for(int w=0;w<4;w++)if(reach[f][nxt[s][w]]<reach[f][s])base[w]=max(base[w],val-1.5f);
        base[u]=max(base[u],val+.7f*(u==5));
    };
    float serve=(busy&&x1!=5)?(lo<=reach[b][s]+5?.4f:-.8f):-2.1f;
    if(x0==9)bump(g,1.2f);
    if(x0==1){
        if(need||x1==5){bump(a,need?0.f:-1.5f);bump(c,.15f);}
        if(busy){bump(b,serve);bump(d,serve+.2f);}
    }
    if(x0==3||x0==5){
        bool match=x0==3?need>0:busy>0;
        for(int i=0;i<np;i++){
            int u=z.p[i];
            if((x0==3)==(u>20)){
                float bias=x0==3?-.35f*(u-21):-.05f*u;
                bump(pots[i],bias,x0==5&&u);
            }else if(!match&&x0==3&&u==lo)bump(pots[i],-.6f,true);
        }
        if(!match)bump(e,-.5f);
    }
    if(mid>=0&&x0==3&&on<2&&x1==1)bump(mid,-.4f);
    base[4]=max(base[4],-2.6f);
    bool ok=x0==1?(f0==a||f0==b||get(z.items,f0)!=1):x0==9?board[f0]==7:
        (board[f0]==8&&((x0==3&&z.p[potAt(f0)]>20)||(x0==5&&z.p[potAt(f0)]==0)))||
        (board[f0]==2&&get(z.items,f0)==1&&z.items<0x1000000u);
    if(!ok)base[5]=-100.f;
    for(int m=0;m<4;m++){
        int w=nxt[s][m];
        if(w/4==q/4)base[m]-=2.4f;
        if(w/4==s/4&&(w==s||base[m]<=-3.79f))base[m]=-100;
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
