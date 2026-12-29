// Variable-duration work assignments. All destinations depend only on the current observation.
#include "arena14.h"
constexpr int NX=400;
struct Memory {
#include "recall.inc"
 int idle=0,held=0,stall=0,freeze=0,last=4,prior=4,job=16,age=0;
 void update(const State&o,const State&z,int a){
    observe(o,z,a);
    idle=o.s[1]/4==z.s[1]/4?idle+1:0;
    held=o.h[1]==z.h[1]?held+1:0;
    freeze=o.h[0]==z.h[0]?freeze+1:0;
    stall=o.s[0]/4==z.s[0]/4&&freeze?stall+1:0;
    prior=last;last=a;
 }
};
struct Input {
 float x[NX],base[16]; int cell[16];
 void build(const State&z,const Memory&r,int t){
    int s=z.s[0],q=z.s[1],h=z.h[0],y=z.h[1],p=z.p[0],v=z.p[1],lo=min(p,v);
    int a=oReach[s],b=bReach[s],g=xReach[s],need=max(0,p-20)+max(0,v-20),busy=(p<=20)+(v<=20);
    int on=0,pl=0,c=-1,d=-1,e=-1,share=-1,other=-1,best=9999,alt=9999;
    for(int f:counters){
        int u=get(z.items,f);
        int ds=reach[f][s],dq=reach[f][q];
        if(u==3){on++;if(c<0||ds<reach[c][s])c=f;}
        if(u==5){pl++;if(d<0||ds<reach[d][s])d=f;}
        if(u!=1)continue;
        if(e<0||ds<reach[e][s])e=f;
        if(faces[f].size()<=1)continue;
        int price=9999,park=9999;
        for(int l=0;l<2;l++){
            int po=pots[l],pen=z.p[l]>20?z.p[l]-21:4;
            price=min(price,4*ds+2*dq+6*cost[f][po]+pen*4);
            park=min(park,4*ds+2*cost[f][a]+4*cost[f][po]+pen*3);
        }
        if(price<best)share=f,best=price;
        if(park<alt)other=f,alt=park;
    }
    int j=0;auto put=[&](float u){x[j++]=u;};
    for(int u:{h,y})for(int typ:{1,3,5,9})put(u==typ);
    for(int u:{p,v}){
        for(int val:{0,21,22,23})put(u==val);
        put(u<=20);put(.05f*min(u,20));put(u<=6);
    }
    put(need/6.f);put(need==0);put(need==1);put(busy*.5f);
    put(ownRole);put(isRing);put(t>=366);put(min(60,400-t)/60.f);
    put(on*.5f);put(pl*.5f);
    for(int u:{s,q}){
        put((u/4%W)*.125f);put((u/4/W)*.125f);
        for(int m=0;m<4;m++)put(u%4==m);
    }
    for(int u:{r.idle,r.held,r.stall,r.freeze,r.clash,r.rest,r.since,r.overdue})put(min(30,u)/30.f);
    for(int l=0;l<10;l++)put(r.rates[l]*(l==0?.05f:l==1||l==9?.15f:.3f));
    for(float w:r.evidence)put(w*.35f);
    for(int u=0;u<16;u++)put(u==r.job);
    for(int u=0;u<4;u++){put(nxt[s][u]/4==q/4);put(nxt[s][u]/4==s/4);}
    for(int f:{a,b,g,pots[0],pots[1],c,d,e,share,other}){
        int act=f<0?4:firstStep[f][s];
        put(f>=0);put(f<0?0:.0625f*min(20,reach[f][s]));put(f<0?0:.0625f*min(20,reach[f][q]));
        put(f>=0&&act==5);put(f>=0&&nxt[s][act]/4==q/4);
        for(int m=0;m<4;m++)put(m==act);
    }
    for(int po:pots){
        put(pcost[po]*.1f);put(minX[po]*.1f);put(cost[b][po]*.0625f);put(cost[a][po]*.0625f);
        put(reach[po][s]<reach[po][q]);
        put(z.p[potAt(po)]<=reach[b][s]+cost[b][po]);put(z.p[potAt(po)]<=reach[po][s]);
        for(int f:{c,share,other})put(f<0?0:.0625f*cost[f][po]);
    }
    while(j<208)put(0);
    for(int pose:{s,q})for(int c=0;c<64;c++)put(c==pose/4);
    // Directional opportunity cost and the other cook's most direct approach.
    for(int f:{a,b,g,pots[0],pots[1],c,d,share}){
        for(int l=0;l<4;l++){
            int u=nxt[s][l];
            put(f<0?0:u/4==q/4?-1.5f:u/4==s/4?-1.f:(reach[f][s]-reach[f][u])*.65f);
        }
        for(int l=0;l<4;l++)put(f>=0&&firstStep[f][q]==l);
    }
    assert(j==NX);while(j<NX)put(0);
    fill(base,base+16,-100.f);fill(cell,cell+16,-1);
    auto add=[&](int m,int f,float w){
        if(f<0)return;
        int a=firstStep[f][s];
        cell[m]=f;
        base[m]=w-.12f*reach[f][s]+.35f*(a==5)-.7f*(nxt[s][a]/4==q/4);
    };
    if(h==1){
        if(need||y==5){add(0,a,need?0:-1.8f);add(5,c,need?.2f:-1.f);}
        if(busy||lo==21){
            float weight=busy?(lo<=reach[b][s]+6?.8f:-.4f):-2.3f;
            if(y==5&&busy<2)weight-=1.9f;
            add(1,b,weight);add(6,d,weight+.16f);
        }
    }else if(h==9)add(2,g,2.f);
    else{
        for(int l=0;l<2;l++){
            int u=z.p[l],f=pots[l];
            if(h==3&&u>20)add(3+l,f,.5f-.8f*(u-21));
            if(h==5&&u<=20)add(3+l,f,1.f-.14f*max(0,u-reach[f][s]));
        }
        if(on+pl<3){
            add(7,e,(h==3?!need:!busy)?.2f:-3.2f);
            if(h==3&&on<2&&need){
                if(share!=e)add(8,share,-1.95f);
                if(other!=e&&other!=share)add(9,other,-2.f);
            }
        }
    }
    base[10]=h==5&&lo>0&&lo<=7?-1.35f:-3.2f;
    for(int m=0;m<4;m++)if(nxt[s][m]/4!=s/4&&nxt[s][m]/4!=q/4)base[11+m]=r.clash||r.stall>=3?-1.2f:-4.1f;
    if(h==3&&y!=3&&on==0&&need&&share>=0&&share==e)base[7]=max(base[7],-1.9f);
 }
};
inline int action18(const State&z,int job,int f){
    if(job>=10)return job==10?4:job-11;
    int a=firstStep[f][z.s[0]];
    if(a==5&&board[f]==8&&z.h[0]==5&&z.p[potAt(f)]!=0)return 4;
    return a;
}
inline bool valid18(const State&z,int j,int f){
    if(j==3||j==4){int u=z.p[j-3];return z.h[0]==3?u>20:u<=20;}
    if(j==5||j==6)return get(z.items,f)==(j==5?3:5);
    if(j>=7&&j<10)return get(z.items,f)==1;
    return true;
}
inline float value18(const State&z){
    float a=0;
    for(int u:z.p)a+=u>20?.18f*(23-u):.575f+.004f*(20-u);
    for(int h:z.h)a+=h==9?.95f:h==3?.094f:h==5?.05f:0.f;
    return a;
}

