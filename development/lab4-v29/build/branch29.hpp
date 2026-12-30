// Local action comparisons with the very same future teammate uniform draws.
// The other cook responds again after every change of our plan.
#ifdef GEOMETRY
#include "geocore29.hpp"
#else
#include "history29.hpp"
#endif
namespace Pair29{
constexpr int NQ=NX29+80;
using Judge=Policy25<NQ,80,48,NA>;
template<int N> inline void scores(const Policy25<N,80,48,NA>*net,const float*x,float*y){
    float a[80],z[48];
    memcpy(a,net->a,sizeof a);memcpy(z,net->b,sizeof z);
    for(int j=0;j<N;j++)if(x[j])for(int k=0;k<80;k++)a[k]+=x[j]*net->A[j][k];
    for(int j=0;j<80;j++){float w=tanhf(a[j]);for(int k=0;k<48;k++)z[k]+=w*net->B[j][k];}
    memcpy(y,net->c,sizeof(float)*NA);
    for(int j=0;j<48;j++){float w=tanhf(z[j]);for(int k=0;k<NA;k++)y[k]+=w*net->C[j][k];}
}
static inline int prior(const Net29*net,const float*x,const float*h,float*y){
    scores(net,x,y);
    for(int j=0;j<NA;j++)y[j]+=h[j];
    return max_element(y,y+NA)-y;
}
inline void encodeQ(const float*x,const float*h,const float*y,int best,float*q){
    memcpy(q,x,NX29*sizeof(float));q+=NX29;
    for(int j=0;j<NA;j++){
        float w=y[j]-y[best];
        q[j]=max(-1.5f,.22f*h[j]);q[j+18]=max(-2.f,.20f*w);
        q[j+36]=expf(w*.58f);q[j+54]=float(j==best);
    }
    float rem=400.f*(1.f-x[0]);
    for(int j=0;j<8;j++)q[72+j]=max(0.f,min(1.f,1.f-rem*(.20f/(1<<j))));
}
struct Override{
    Net29 net;
    Judge judge;
    float penalty,thresh,maxgap,tmin;
    int choose(const float*x,const float*h,float draw,bool greedy)const{
        float score[NA],qarg[NQ],value[NA];
        int a=prior(&net,x,h,score);
        if(x[0]*400.f+.1f<tmin||penalty>40.f)return a;
        encodeQ(x,h,score,a,qarg);
        scores(&judge,qarg,value);
        int best=a;float m=thresh;
        for(int j=0;j<NA;j++)if(j!=a&&h[j]>-40.f&&score[j]+maxgap>=score[a]){
            float gain=value[j]-value[a]-penalty*(score[a]-score[j]);
            if(gain>m){m=gain;best=j;}
        }
        return best;
    }
};
struct Setup{
    int id,t,begin,opt,score;
    World z;
    Profile29 mem;
};
struct Context{
    int i,j,q,shake;
    float temp,uniforms[400];
    const Net29* policy;
};
struct Fork{
    World z;
    Profile29 mem;
    int t,opt,score,span;
    float x[NX29],bias[NA],pred[NA];
};
static Fork saved[401];
static int run(const Context&ctx,int init,Profile29 mem,int force,int*timeline,float*credit,int*count){
    const int i=ctx.i,j=ctx.j;int k=-1,began=-1,score=0;
    for(int t=init;t<400;t++){
        World z=all[0];
        int a=k<0?-1:mem.action(z,i,t,k,t-began);
        if(a<0){
            float x[NX29+16],h[NA],y[NA];int u=mem.features(z,i,t,x,h);
            assert(u<=NX29);fill(x+u,x+NX29,0.f);
            int opt=prior(ctx.policy,x,h,y);
            k=opt;
            if(force>=0&&t==init)k=force;
            else if(ctx.shake&&((mem.tail>=3&&mem.tail%4==3)||mem.empty>=28&&mem.empty%5==3||mem.memo.blocked>=7&&t%5==0)){
                int old=k;y[k]-=100.f;
                int alt=max_element(y,y+NA)-y;
                if(h[alt]>-40.f)k=alt;
                y[old]+=100.f;
            }
            if(count&&k==opt&&t>=10&&t<=396){
                auto&r=saved[(*count)++];r.z=z;r.mem=mem;r.t=t;r.opt=k;r.score=score;
                memcpy(r.x,x,sizeof r.x);memcpy(r.bias,h,sizeof r.bias);memcpy(r.pred,y,sizeof r.pred);
            }
            began=t;a=mem.action(z,i,t,k,0);if(a<0)a=4;
        }
        int b=peers[ctx.q].sample(z,t,ctx.temp,j,ctx.uniforms[t]);
        B acts[2],raw[2][NF];acts[i]=a;acts[j]=b;
        move24(acts,raw[0]);
        mem.note(z,all[0],i,a,t+1);
        if(mem.interrupt(z,all[0],i,a,t+1-began,k))k=-1;
        score+=raw[0][5]+raw[1][5];
        float val=score;
        auto&after=all[0];
        for(int r=0;r<2;r++){
            int p=after.stage[r];
            val+=p>20?.202f*(23-p):.784f-.0082f*p;
            int hand=after.hand[r];
            val+=hand==9?.923f:hand==3?.081f:hand==5?.045f:0.f;
        }
        credit[t]=val;timeline[t]=score;
    }
    return score;
}
static inline int alternative(const Fork&f, int mode){
    float best=-1.e9f;
    int id=-1;
    for(int j=0;j<NA;j++){
        if(j==f.opt||f.bias[j]<-40||j>=12&&mode==1)continue;
        float merit=f.pred[j]-(j>=12?1.3f:0.f);
        if(mode>0)merit-= (mode==1?4.4f:2.6f)*logf(-logf(max(.00001f,min(.99999f,rand25()))));
        if(merit>best)best=merit,id=j;
    }
    return id;
}
// Each record corresponds to exactly one different intervention at a decision boundary.
PUBLIC int pairs29(int seed,int rows,int forks,int shake,const int*init,const int*ids,const float*temp,
                const Net29*net,float*data,float*info,int*total){
    rg.seed(seed);n=1;int used=0;
    for(int r=0;r<rows;r++){
        Context ctx;ctx.i=r%2;ctx.j=1-ctx.i;ctx.q=ids[r];ctx.temp=temp[r];ctx.policy=net;ctx.shake=shake;
        for(float&u:ctx.uniforms)u=rand25();
        reset24(init+2*r);
        Profile29 x;x.initialize(all[0],ctx.i);
        int nsave=0,base[400],branch[400];float cb[400],ca[400];
        int best=run(ctx,0,x,-1,base,cb,&nsave);total[r]=best;
        int order[400];float weight[400];
        for(int j=0;j<nsave;j++){
            order[j]=j;
            auto&w=saved[j];
            float gap=60.f;
            for(int k=0;k<NA;k++)if(k!=w.opt)gap=min(gap,w.pred[w.opt]-w.pred[k]);
            float priority=(w.t>=335?1.6f:1.f)*(gap>9.f?.27f:1.05f)/(1.f+.11f*gap);
            weight[j]=logf(max(1e-7f,rand25()))/priority;
        }
        sort(order,order+nsave,[&](int i,int j){return weight[i]>weight[j];});
        int done=0;
        for(int j=0;j<nsave&&done<forks;j++){
            auto&f=saved[order[j]];
            int mode=rg()%10;
            int a=alternative(f,mode<6?0:mode<9?1:2);
            if(a<0||f.pred[f.opt]-f.pred[a]>16.f)continue;
            all[0]=f.z;
            int alt=f.score+run(ctx,f.t,f.mem,a,branch,ca,nullptr);
            encodeQ(f.x,f.bias,f.pred,f.opt,data+used*NQ);
            auto y=info+used*12;
            y[0]=f.opt;y[1]=a;y[2]=f.t;y[3]=r;y[4]=best;y[5]=alt;y[6]=f.pred[f.opt]-f.pred[a];
            for(int l=0;l<4;l++){
                int stop=min(f.t+(36<<l),399);
                y[7+l]=stop==399?alt-best:ca[stop]+f.score-cb[stop];
            }
            y[11]=f.score;done++;used++;
        }
    }
    return used;
}
#define Fn Override
#define forkmemory Profile29
#define NIN NX29
#define equivalent eq29Q
#define resume25 pairedReplay
#include "resume25.h"
#undef resume25
#undef Fn
#undef NIN
#undef forkmemory
#undef equivalent
}

