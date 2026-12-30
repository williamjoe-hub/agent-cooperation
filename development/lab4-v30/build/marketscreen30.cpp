#include "market30.cpp"
namespace Exchange {
struct Judge{
    float A[DIM][128],a[128],B[128][64],b[64],C[64][96],c[96];
    void eval(const float*x,float*y)const{
        float r[128],s[64];
        memcpy(r,a,sizeof r);memcpy(s,b,sizeof s);memcpy(y,c,sizeof c);
        for(int j=0;j<DIM;j++)if(x[j])for(int k=0;k<128;k++)r[k]+=A[j][k]*x[j];
        for(int j=0;j<128;j++){
            float u=tanhf(r[j]);for(int k=0;k<64;k++)s[k]+=B[j][k]*u;
        }
        for(int j=0;j<64;j++){
            float u=tanhf(s[j]);for(int k=0;k<96;k++)y[k]+=C[j][k]*u;
        }
    }
};
struct Gates{
    float margin,blend,positive,penalty,period,delay,finish,mode,confidence,gap;
    int choice(const Session&ctx,const Plan&p,const Decision&dec,const Judge*judges,int count,int last)const{
        int a=dec.fav,t=p.turn;
        if(!count||t<int(delay)||t>=int(finish)||t-last<int(period))return a;
        int h=all[0].hand[ctx.me];
        bool busy=p.agent.tail>1||p.agent.memo.blocked>0||p.agent.empty>21;
        if(mode==1&&!busy&&(a<12||a>=18))return a;
        if(mode==2&&!busy&&h!=1&&t<330)return a;
        if(mode==3&&!busy&&t<310)return a;
        if(mode==4&&h!=1&&!busy)return a;
        if(mode==5&&!busy)return a;
        float x[DIM],r[96],v[countA]={},sq[countA]={};
        for(int j=0;j<DIM;j++)x[j]=float(max(-127,min(127,int(lrintf(dec.x[j]*64.f)))))/64.f;
        for(int k=0;k<count;k++){
            judges[k].eval(x,r);
            float b[countA];
            for(int j=0;j<countA;j++)b[j]=((1.f-blend)*r[j]+blend*(positive*r[24+j]+r[48+j]))/6.f;
            for(int j=0;j<countA;j++){
                float d=b[j]-b[a];v[j]+=d;sq[j]+=d*d;
            }
        }
        float best=margin;int take=a;
        for(int j=0;j<countA;j++){
            if(j==a||!(dec.mask>>j&1))continue;
            float delta=max(0.f,dec.raw[a]-dec.raw[j]);
            if(gap>0&&delta>gap&&!busy)continue;
            float mean=v[j]/count,d=mean-confidence*sqrtf(max(0.f,sq[j]/count-mean*mean));
            d-=penalty*delta;
            if(mode==6&&j>=12&&j<18&&!busy)continue;
            if(mode==7&&j>=12&&j<18)continue;
            if(mode==8&&j<12&&j!=1&&j<6)continue;
            if(d>best)best=d,take=j;
        }
        return take;
    }
};
PUBLIC int screen_residual30(int jobs,const int*g,const Teacher*net,const int16_t*ids,const float*draws,
              const int16_t*orig,int nj,const Judge*judges,const Gates*gate,int16_t*res,int16_t*trace){
    n=1;int mismatch=0;
    for(int s=0;s<jobs;s++){
        int k=ids[3*s],q=1-k,begin=ids[3*s+2];
        Session ctx{g,k,ids[3*s+1],draws+400*s,net,1.f};
        auto src=orig+s*400*24;
        int pos[2];pos[k]=src[0];pos[q]=src[1];
        reset24(pos);
        Plan plan{};plan.agent.initialize(all[0],k);
        pier::Scene z{};z.init(pos[k],pos[q],k);
        int last=-400,changes=0,score=0,jams=0,late=0,choices=0;
        for(int t=0;t<400;t++){
            auto f=src+24*t;
            if(t<=begin&&(f[0]!=z.p[0]||f[1]!=z.p[1]||f[2]!=z.h[0]||f[3]!=z.h[1]))return -t-1;
            int a=f[6];
            bool intervene=false;
            int b=peers[ctx.index].sample(all[0],t,1.f,q,ctx.u[t]);
            if(t<begin){mismatch+=b!=f[7];b=f[7];}
            else{
                a=plan.task<0?-1:plan.agent.action(all[0],k,t,plan.task,t-plan.begin);
                if(a<0){
                    Decision dec;dec.examine(plan,ctx,all[0]);
                    choices++;
                    int u=nj?gate->choice(ctx,plan,dec,judges,nj,last):dec.fav;
                    if(u!=dec.fav){intervene=true;last=t;changes++;}
                    a=assign_task(plan,ctx,u);
                }
            }
            int feed,plate,sale,jam;z.tick(g,a,b,feed,plate,sale,jam);
            score+=plan.update(ctx,a,b);
            if(z.p[0]!=all[0].pose[k]||z.p[1]!=all[0].pose[q]||z.h[0]!=all[0].hand[k])return -999-t;
            jams+=jam;late+=z.dry>26;
            if(trace){
                auto out=trace+6*(s*400+t);out[0]=a;out[1]=b;out[2]=score;out[3]=plan.task;out[4]=intervene;out[5]=changes;
            }
        }
        auto y=res+s*6;y[0]=score;y[1]=changes;y[2]=jams;y[3]=late;y[4]=choices;y[5]=last;
    }
    return mismatch;
}
}
