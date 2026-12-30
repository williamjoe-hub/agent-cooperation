// Single-move policy improvement by common-random-number re-simulation under the same expert.
#include "turnoutbase30.h"
#include "pier30.h"
#include "helm30.h"
namespace Local30 {
#ifdef MULTI
using Teacher=Net29;
using Actor=Profile29;
constexpr int countX=NX29,countA=24,shake=1;
#else
using Teacher=Policy25<NIN,80,48,NA>;
using Actor=Seer;
constexpr int countX=NIN,countA=18,shake=0;
#endif
struct Session{
    const int*g;
    int me,index;
    const float*u;
    const Teacher*net;
    float temp;
};
struct Plan{
    Actor agent;
    int task=-1,begin=-1,turn=0;
    int steer(const Session&ctx){
        auto &z=all[0];
        int a=task<0?-1:agent.action(z,ctx.me,turn,task,turn-begin);
        if(a>=0)return a;
        float f[countX+16],h[countA];
        int d=agent.features(z,ctx.me,turn,f,h);
        if(d<countX)fill(f+d,f+countX,0.f);
        int k=ctx.net->choose(f,h,0.f,true);
        if(shake&&((agent.tail>=3&&agent.tail%4==3)||(agent.empty>=28&&agent.empty%5==3)||(agent.memo.blocked>=7&&turn%5==0))){
            h[k]-=100.f;int r=ctx.net->choose(f,h,0.f,true);if(h[r]>-40)k=r;
        }
        task=k;begin=turn;
        a=agent.action(z,ctx.me,turn,task,0);
        return a<0?4:a;
    }
    int update(const Session&ctx,int a,int partner=-1,bool reset=false){
        int i=ctx.me;
        World z=all[0];
        int b=partner<0?peers[ctx.index].sample(z,turn,ctx.temp,1-i,ctx.u[turn]):partner;
        B acts[2],items[2][NF];acts[i]=a;acts[1-i]=b;
        move24(acts,items[0]);turn++;
        agent.note(z,all[0],i,a,turn);
        if(reset||(task>=0&&agent.interrupt(z,all[0],i,a,turn-begin,task)))task=-1;
        return items[0][5]+items[1][5];
    }
};
struct Shot{
    Plan plan;
    World world;
    int action;
    int earnings;
};
static Shot shots[400];
static float credit[401],delivery[401];
static int valid[400];
inline float amount(const World &z){
    float val=0.;
    for(int j=0;j<2;j++){
        int s=z.stage[j],v=z.hand[j];
        val+=s>20?.199f*(23-s):.763f-.0078f*s;
        val+=v==9?.911f:v==3?.079f:v==5?.051f:0.f;
    }
    return val;
}
constexpr int D=1056; // task geometry + own move + current plan and its duration
inline void explain(const Session&ctx,pier::Scene&state,const Plan&plan,int move,float*x){
    float h[40];int cells[16];
    helm::encode(ctx.g,state,x,h,cells);
    fill(x+1024,x+D,0.f);
    x[1024+move]=1.f;
    if(plan.task>=0)x[1030+plan.task]=1.f;
    x[1054]=min(1.f,(plan.turn-plan.begin)*.13f);x[1055]=plan.turn==plan.begin;
}
inline int observe(const Session&ctx,const int*pos,int batch,int requests,int horizon,signed char*rows,float*dest){
    Plan plan{};int k=ctx.me;auto g=ctx.g;
    reset24(pos);plan.agent.initialize(all[0],k);
    pier::Scene local{};local.init(pos[k],pos[1-k],k);
    int count=0;
    int selected[400],size=0;
    int limit=0;
    for(int t=0;t<400;t++){
        auto&z=all[0];
        int act=plan.steer(ctx);
        auto&entry=shots[t];entry={plan,z,act,count};
        int next=pier::go(g,local.p[0],act)/4,other=local.p[1]/4;
        int me=local.p[0]/4;
        int d=abs(other%g[0]-me%g[0])+abs(other/g[0]-me/g[0]);
        int focus=(act==4||d<=2||local.stagnant>1||local.dry>23||local.blocked[0]);
        bool take=t>=12&&t<398&&t>=limit&&(focus||plan.begin==t||rg()%5==0);
        if(take){
            int idx=size++;
            selected[idx]=t;limit=t+1+(rg()%4);
            int mask=0;
            for(int r=0;r<6;r++)if(helm::legal(g,local,r)||r==act)mask|=1<<r;
            valid[t]=mask;
            // Use reservoir sampling. Final chosen states are re-encoded in a single pass.
        }
        int b=peers[ctx.index].sample(z,t,ctx.temp,1-k,ctx.u[t]);
        count+=plan.update(ctx,act,b);
        int x,y,a,j;local.tick(g,act,b,x,y,a,j);
        delivery[t]=float(count);credit[t]=count+amount(all[0]);
        if(local.p[0]!=all[0].pose[k]||local.p[1]!=all[0].pose[1-k]||local.h[0]!=all[0].hand[k]||local.h[1]!=all[0].hand[1-k])return -t-1;
    }
    if(size<requests)return -501;
    for(int j=0;j<requests;j++)swap(selected[j],selected[j+rg()%(size-j)]);
    sort(selected,selected+requests);
    local=pier::Scene{};local.init(pos[k],pos[1-k],k);
    int slot=0;
    for(int t=0;slot<requests;t++){
        Shot &saved=shots[t];
        if(t==selected[slot]){
            int best=saved.action;
            float x[D];explain(ctx,local,saved.plan,best,x);
            for(int j=0;j<D;j++)rows[slot*D+j]=static_cast<signed char>(max(-127,min(127,int(lrintf(x[j]*64.f)))));
            float *out=dest+slot*32;
            fill(out,out+32,-8.f);
            out[0]=batch;out[1]=t;out[2]=best;out[3]=valid[t];out[4]=count;out[5]=k;out[6]=saved.plan.task;out[7]=ctx.index;
            for(int l=0;l<4;l++)out[8+6*l+best]=0;
            int until=min(400,t+horizon);
            for(int r=0;r<6;r++){
                if(r==best||!(valid[t]&(1<<r)))continue;
                all[0]=saved.world;
                int total=saved.earnings;
                Plan p=saved.plan;float sum=0.,mass=0.,early=0.,late=0.;
                for(int now=t;now<until;now++){
                    int move=now==t?r:p.steer(ctx);
                    total+=p.update(ctx,move,-1,now==t);
                    float delta=total+amount(all[0])-credit[now];
                    float w=now-t<5?.12f:now-t<12?.55f:1.f;
                    sum+=w*delta;mass+=w;
                    if(now-t==16||now+1==until&&now-t<16)early=delta;
                    late=delta;
                }
                out[8+r]=sum/mass;
                out[14+r]=early;
                out[20+r]=late;
                out[26+r]=total-delivery[until-1];
            }
            slot++;
        }
        int mate=peers[ctx.index].sample(saved.world,t,ctx.temp,1-k,ctx.u[t]);
        int x,y,a,j;local.tick(g,saved.action,mate,x,y,a,j);
    }
    return count;
}
PUBLIC int train_residual30(int seed,int jobs,int requests,int horizon,const int*g,const Teacher*net,const int*pos,const int*ids,const float*draws,const float*temps,signed char*rows,float*target){
    n=1;rg.seed(seed);int total=0;
    for(int b=0;b<jobs;b++){
        Session ctx{g,b%2,ids[b],draws+400*b,net,temps[b]};
        int val=observe(ctx,pos+b*2,b,requests,horizon,rows+D*b*requests,target+32*b*requests);
        if(val<0)return val;
        total+=val;
    }
    return total;
}
}

