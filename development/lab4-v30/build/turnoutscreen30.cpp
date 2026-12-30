#include "turnout30.cpp"
namespace Local30{
struct Judge{
    float A[D][128],a[128],B[128][64],b[64],C[64][32],c[32];
    void eval(const float*x,float*y)const{
        float r[128],s[64];
        memcpy(r,a,sizeof r);memcpy(s,b,sizeof s);memcpy(y,c,sizeof c);
        for(int j=0;j<D;j++)if(x[j])for(int k=0;k<128;k++)r[k]+=A[j][k]*x[j];
        for(int j=0;j<128;j++){
            float u=tanhf(r[j]);for(int k=0;k<64;k++)s[k]+=B[j][k]*u;
        }
        for(int j=0;j<64;j++){
            float u=tanhf(s[j]);for(int k=0;k<32;k++)y[k]+=C[j][k]*u;
        }
    }
};
struct Gates{
    float margin,blend,positive,rest,period,delay,finish,mask,confidence,effort;
    bool consider(const Session&ctx,pier::Scene&z,Plan&plan,int a,int last)const{
        int t=plan.turn;if(t>=int(finish)||t<int(delay)||t-last<period)return false;
        int self=z.p[0]/4,other=z.p[1]/4,w=ctx.g[0],next=pier::go(ctx.g,z.p[0],a)/4;
        int d=abs(self%w-other%w)+abs(self/w-other/w);
        bool traffic=d<=2||z.blocked[0]||z.stagnant>=2||z.dry>23||a==4;
        bool opening=plan.begin==plan.turn;
        int mode=int(mask);
        if(mode==1&&!traffic)return false;
        if(mode==2&&!traffic&&!opening)return false;
        if(mode==3&&(!traffic||a==5))return false;
        if(mode==4&&!opening&&a!=4)return false;
        if(mode==5&&a==5)return false;
        if(mode==6&&t<307&&!traffic)return false;
        if(mode==7&&!(a==4||next==other||z.blocked[0]||z.stagnant>1||z.dry>=30))return false;
        return true;
    }
    int choice(const Session&ctx,pier::Scene&z,Plan&plan,int a,const Judge*judges,int count)const{
        float x[D],r[32],v[6]={},sq[6]={};explain(ctx,z,plan,a,x);
        for(int k=0;k<count;k++){
            judges[k].eval(x,r);float b[6];
            for(int j=0;j<6;j++){
                float u=r[j]*.68f+r[6+j]*.13f+r[12+j]*.19f;
                float raw=r[18+j]*positive+r[24+j];
                b[j]=((1-blend)*u+blend*raw)/6.f;
            }
            for(int j=0;j<6;j++){
                float u=b[j]-b[a];v[j]+=u;sq[j]+=u*u;
            }
        }
        float best=margin;int take=a;
        for(int j=0;j<6;j++){
            if(j==a||!helm::legal(ctx.g,z,j))continue;
            float m=v[j]/count;
            float q=m-confidence*sqrtf(max(0.f,sq[j]/count-m*m));
            if(j==4)q-=rest;
            if(a==5)q-=effort;
            if(q>best)best=q,take=j;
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
                a=plan.steer(ctx);
                if(nj&&gate->consider(ctx,z,plan,a,last)){
                    choices++;
                    int u=gate->choice(ctx,z,plan,a,judges,nj);
                    if(u!=a){intervene=true;a=u;last=t;changes++;}
                }
            }
            int feed,plate,sale,jam;z.tick(g,a,b,feed,plate,sale,jam);
            score+=plan.update(ctx,a,b,intervene);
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
