// Semi-Markov tasks; a selected workstation is pursued until the next decision.
#include "arena14.h"
constexpr int NX=128,NA=16;
struct Memory{
 int held=0,idle=0,freeze=0,quiet=0,last=4,clash=0;
 float tasks=0,bowls=0,service=0;
 void update(const State&o,const State&z,int a){
    held=o.h[1]==z.h[1]?held+1:0;
    idle=o.s[1]/4==z.s[1]/4?idle+1:0;
    freeze=o.h[0]==z.h[0]?freeze+1:0;
    quiet=o.p[0]==z.p[0]&&o.p[1]==z.p[1]?quiet+1:0;
    tasks=.98f*tasks+(held==0);
    service=.987f*service+(o.h[1]==3&&z.h[1]==1&&o.items==z.items);
    bowls=.987f*bowls+(o.h[1]==5&&z.h[1]==9);
    clash=nxt[o.s[0]][a]!=z.s[0]?clash+1:0;
    last=a;
 }
};
struct Input{
 float x[NX],base[NA];int target[NA];
 void build(const State&z,const Memory&r,int t){
    int s=z.s[0],q=z.s[1],h=z.h[0],y=z.h[1];
    int a=oReach[s],b=bReach[s],g=xReach[s],c=-1,d=-1,e=-1,m=-1;
    int p=z.p[0],v=np>1?z.p[1]:24,lo=min(p,v),need=max(p-20,0)+(np==2?max(v-20,0):0),busy=(p<=20)+(v<=20);
    int on=0,pl=0;
    for(uint32_t it=z.items;it;it>>=8){
        int f=it&127;
        int& u=it&128?d:c;
        if(u<0||reach[f][s]<reach[u][s])u=f;
        (it&128?pl:on)++;
    }
    int price=9999;
    if(h==3||h==5)for(int f:counters)if(get(z.items,f)==1){
        if(e<0||reach[f][s]<reach[e][s])e=f;
        if(faces[f].size()<2)continue;
        int ds=reach[f][s],dq=reach[f][q];
        for(int j=0;j<np;j++){
            int u=z.p[j],po=pots[j];
            if((h==3)!=(u>20))continue;
            int val=3*max(ds,dq)+3*ds+5*cost[f][po]+(h==3?(u-21)*4:0);
            if(val<price)price=val,m=f;
        }
    }
    int j=0;auto put=[&](float f){x[j++]=f;};
    auto norm=[](int a){return min(16,max(0,a))*.0625f;};
    for(int u:{h,y})for(int k:{1,3,5,9})put(u==k);
    put(ownRole);put(isRing);put(np==1);put(need/6.f);put(busy*.5f);put(on*.5f);put(pl*.5f);put(t>=370);
    for(int l=0;l<2;l++){
        int u=l?v:p,f=pots[min(np-1,l)],ds=reach[f][s],dq=reach[f][q];
        for(int k:{0,21,22,23,24})put(u==k);
        put(u<=20);put(min(20,u)*.05f);put(u<=6);
        put(norm(ds));put(norm(dq));put(ds<dq);put(ds==dq);
        put(norm(cost[a][f]));put(norm(cost[b][f]));put(norm(minX[f]));put(norm(pcost[f]));
        put(u<=ds);put(u<=reach[b][s]+cost[b][f]);put(u<=reach[b][q]+cost[b][f]);
        put(norm(reach[a][s]+cost[a][f]));
    }
    for(int f:{a,b,g,c,d,e,m,pots[0],np==2?pots[1]:-1}){
        int l=f<0?-1:firstStep[f][s];
        put(f>=0);put(f>=0?norm(reach[f][s]):0);put(f>=0?norm(reach[f][q]):0);
        put(l==5);put(l>=0&&nxt[s][l]/4==q/4);
    }
    for(int u:{s,q}){
        put(u/4%W*.125f);put(u/4/W*.125f);
        for(int l=0;l<4;l++)put(u%4==l);
    }
    for(int l=0;l<6;l++)put(l==r.last);
    put(norm(r.held));put(norm(r.idle));put(norm(r.freeze));put(norm(r.quiet));put(norm(r.clash));
    put(r.tasks*.125f);put(r.service*.25f);put(r.bowls*.5f);put(norm(400-t));
    assert(j==NX);
    for(int l=0;l<NA;l++)base[l]=-100.f,target[l]=-1;
    auto add=[&](int slot,int f,float w){
        if(f<0)return;
        int move=firstStep[f][s];
        target[slot]=f;
        base[slot]=w+(move==5?.42f:0.f)-(nxt[s][move]/4==q/4?1.8f:0.f);
    };
    for(int l=0;l<4;l++){
        int u=nxt[s][l];
        if(u/4!=s/4)base[l]=u/4==q/4?-5.3f:-3.9f;
    }
    base[4]=-3.35f;
    if(h==9)add(5,g,1.9f);
    if(h==1){
        if(need||y==5||y==9){add(5,a,need?.5f:-.6f);add(7,c,.8f);}
        if(busy||lo==21&&y==3){
            float w=!busy?-1.5f:y==5&&busy==1?-1.2f:(lo<=reach[b][s]+5?.85f:-.25f);
            add(6,b,w);add(8,d,w+.25f);
        }
        if(!need&&y==5)base[4]=-.4f;
    }
    if(h==3||h==5){
        bool ok=h==3?need:busy;
        for(int l=0;l<np;l++){
            int u=z.p[l];
            if((u>20)==(h==3))add(5+l,pots[l],h==3?.95f-.36f*(u-21):1.1f-.055f*u);
            else if(h==3&&!ok&&u==lo)add(5+l,pots[l],-.15f);
        }
        if(z.items<0x1000000u){
            add(7,e,ok?-3.1f:.05f);
            if(m!=e&&on+pl<3)add(8,m,y==1&&h==3?-1.15f:-2.5f);
        }
    }
    // For obstructed lanes offer an evasive first step, then retry the job.
    for(int l=5;l<=8;l++)if(target[l]>=0){
        int f=target[l],dir=firstStep[f][s];
        if(nxt[s][dir]/4!=q/4)continue;
        for(int k=0;k<4;k++){
            int u=nxt[s][k];
            if(u/4!=s/4&&u/4!=q/4)base[k]=max(base[k],base[l]+.55f-.38f*(reach[f][u]-reach[f][s]));
        }
        base[4]=max(base[4],base[l]+.7f);
    }
 }
};
int primitive(const State&z,int task,int f){
 if(task<5)return task;
 int a=firstStep[f][z.s[0]];
 if(a==5&&board[f]==8){
    int v=z.p[potAt(f)];
    if((z.h[0]==5&&v!=0)||(z.h[0]==3&&v<=20))return 4;
 }
 return a;
}
inline bool stop(const State&o,const State&z,int act,int task,int dt){
 if(task<5||dt>=7||act==5||o.h[0]!=z.h[0]||o.h[1]!=z.h[1]||o.items!=z.items||nxt[o.s[0]][act]!=z.s[0])return true;
 for(int i=0;i<np;i++)if((o.p[i]>20||z.p[i]==0)&&o.p[i]!=z.p[i])return true;
 return false;
}

