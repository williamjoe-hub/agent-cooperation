// Learn state-dependent option returns by intervening at a skill boundary.
// Each eligible choice has a matched continuation under the same partner and random numbers.
#include "turnout30.cpp"
namespace Exchange {
using namespace Local30;
constexpr int DIM=1344,OUT=104;
struct Decision {
    float x[DIM];
    int mask=0;
    int fav=-1;
    float raw[countA];
    void examine(Plan &p,const Session &ctx,const World&z) {
        float h[countA],first[80],second[48];
        fill(x,x+DIM,0.f);
        int d=p.agent.features(z,ctx.me,p.turn,x,h);
        assert(d<=countX);
        const Teacher&t=*ctx.net;
        memcpy(first,t.a,sizeof first);memcpy(second,t.b,sizeof second);
        memcpy(raw,t.c,sizeof raw);
        for(int j=0;j<countX;j++)if(x[j])for(int k=0;k<80;k++)first[k]+=x[j]*t.A[j][k];
        for(int j=0;j<80;j++){float v=tanhf(first[j]);for(int k=0;k<48;k++)second[k]+=v*t.B[j][k];}
        for(int j=0;j<48;j++){
            float v=tanhf(second[j]);x[1216+j]=v;
            for(int k=0;k<countA;k++)raw[k]+=v*t.C[j][k];
        }
        int k=0;mask=0;
        for(int j=0;j<countA;j++){raw[j]+=h[j];if(raw[j]>raw[k])k=j;if(h[j]>-40)mask|=1<<j;}
        if(shake&&((p.agent.tail>=3&&p.agent.tail%4==3)||(p.agent.empty>=28&&p.agent.empty%5==3)||(p.agent.memo.blocked>=7&&p.turn%5==0))){
            raw[k]-=100.f;int j=max_element(raw,raw+countA)-raw;if(h[j]>-40)k=j;
        }
        fav=k;
        x[1264+k]=1;
        for(int j=0;j<countA;j++){
            x[1288+j]=h[j]>-40;
            x[1312+j]=(mask>>j&1)?clamp((raw[j]-raw[k])*.19f,-1.7f,.9f):0.f;
        }
        x[1336]=z.hand[ctx.me]==1;x[1337]=z.hand[ctx.me]==3;x[1338]=z.hand[ctx.me]==5;
        x[1339]=p.agent.tail>1;x[1340]=p.agent.empty>=21;x[1341]=p.agent.memo.blocked>0;
        x[1342]=p.turn/400.f;x[1343]=max(0.f,1.f-(400-p.turn)/55.f);
    }
};
inline int assign_task(Plan &p,const Session&ctx,int task) {
    p.task=task;p.begin=p.turn;
    int a=p.agent.action(all[0],ctx.me,p.turn,task,0);
    return a<0?4:a;
}
inline float stockvalue(const World &z){
    float val=0.;
    for(int j=0;j<2;j++){
        int s=z.stage[j],v=z.hand[j];
        val+=s>20?.212f*(23-s):.814f-.0081f*s;
        val+=v==9?.921f:v==3?.093f:v==5?.054f:0.f;
    }
    for(int k=0;k<length;k++)val+=z.stock[k]==3?.041f:z.stock[k]==9?.668f:z.stock[k]==5?.016f:0.f;
    return val;
}
struct Occasion{Shot s;Decision query;};
static Occasion at[400];
int learn(const Session&ctx,const int*pos,int batch,int requested,int limit,int width,signed char*rows,float*dest){
    Plan p{};int i=ctx.me;
    reset24(pos);p.agent.initialize(all[0],i);
    int orders=0,used=0,when[400];
    for(int t=0;t<400;t++){
        auto &z=all[0];int a=p.task<0?-1:p.agent.action(z,i,t,p.task,t-p.begin);
        if(a<0){
            auto &r=at[t];r.query.examine(p,ctx,z);
            a=assign_task(p,ctx,r.query.fav);
            if(t>=10&&t<399&&__builtin_popcount(r.query.mask)>=2){
                r.s={p,z,a,orders};when[used++]=t;
            }
        }
        orders+=p.update(ctx,a);
        credit[t]=orders+stockvalue(all[0]);delivery[t]=orders;
    }
    if(!used)return -501;
    for(int q=0;q<min(used,requested);q++)swap(when[q],when[q+rg()%(used-q)]);
    for(int q=0;q<requested;q++){
        int t=when[q%used];auto &r=at[t];auto &v=r.query;auto &s=r.s;
        auto X=rows+q*DIM;
        for(int l=0;l<DIM;l++)X[l]=static_cast<signed char>(max(-127,min(127,int(lrintf(v.x[l]*64.f)))));
        auto y=dest+q*OUT;
        fill(y,y+OUT,-8.f);y[0]=batch;y[1]=t;y[2]=v.fav;y[3]=v.mask;y[4]=orders;y[5]=i;y[6]=ctx.index;y[7]=used;
        for(int k=0;k<4;k++)y[8+k*24+v.fav]=0.f;
        int alternatives[24],u=0;
        for(int k=0;k<countA;k++)if((v.mask>>k&1)&&k!=v.fav)alternatives[u++]=k;
        int first=min(3,width);
        for(int j=0;j<min(u,first);j++){
            int best=j;
            for(int l=j+1;l<u;l++)if(v.raw[alternatives[l]]>v.raw[alternatives[best]])best=l;
            swap(alternatives[j],alternatives[best]);
        }
        for(int j=first;j<min(u,width);j++)swap(alternatives[j],alternatives[j+rg()%(u-j)]);
        int end=min(t+limit,400);
        for(int l=0;l<min(u,width);l++){
            int k=alternatives[l];
            all[0]=s.world;Plan a=s.plan;
            int earned=s.earnings;
            float sum=0,mass=0,rel=0,shortgain=0;
            for(int j=t;j<end;j++){
                int move=j==t?assign_task(a,ctx,k):a.steer(ctx);
                earned+=a.update(ctx,move);
                rel=earned+stockvalue(all[0])-credit[j];
                float w=(j-t<8?.06f:j-t<18?.48f:1.f);
                sum+=rel*w;mass+=w;
                if(j-t<25)shortgain=rel;
            }
            y[8+k]=sum/mass;y[32+k]=shortgain;y[56+k]=rel;y[80+k]=earned-delivery[end-1];
        }
    }
    return orders;
}
PUBLIC int train_market30(int seed,int jobs,int requests,int horizon,int width,const int*g,const Teacher*net,
 const int*pos,const int*ids,const float*draws,const float*temps,signed char*rows,float*target){
    n=1;rg.seed(seed);int total=0;
    for(int b=0;b<jobs;b++){
        Session ctx{g,b%2,ids[b],draws+400*b,net,temps[b]};
        int val=learn(ctx,pos+b*2,b,requests,horizon,width,rows+DIM*b*requests,target+OUT*b*requests);
        if(val<0)return val;total+=val;
    }
    return total;
}
}
