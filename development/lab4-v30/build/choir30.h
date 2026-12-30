// Differentiable path aggregation. Marginalize the intended station before taking a step.
// All macros propose their feasible first actions. An individual command can be shared
// by several tasks and may therefore receive evidence from all of them.
namespace choir{
using namespace pier;
CF void context(const int*g,const Scene&z,float*h){
    int s=z.p[0],q=z.p[1],prev=z.prior[0],l=z.quiet[0];
    for(int a=0;a<6;a++){
        int u=go(g,s,a);
        bool reverse=l>1&&a<4&&u/4==prev;
        float prior=reverse?-.81f:0.f;
        if(z.blocked[0]>=2&&u/4==q/4)prior-=2.1f;
        if(z.stagnant>=3&&u==s&&a!=5)prior-=.81f;
        if(z.h[0]!=5&&z.still[0]>=4&&a==4)prior-=1.04f;
        if(a<4&&u/4==prev&&z.dry>=22&&l>2)prior-=.98f;
        h[1296+a]=prior;
    }
}
struct Mix{
    float t[16],c[96],total[6],p[6];
    CF void run(const float*y,const float*h,float eta){
        float high=-1.e12f;
        for(int j=0;j<16;j++){
            t[j]=h[j]>-40.f?eta*transit::score(y,h,j):-1.e15f;
            high=fmaxf(high,t[j]);
        }
        float s=0.f;
        for(int j=0;j<16;j++){
            t[j]=expf(t[j]-high);s+=t[j];
        }
        float u[6];
        for(int a=0;a<6;a++){
            total[a]=0.f;u[a]=0.f;
            if(a==5)continue;
            float w=0.f;for(int l=0;l<32;l++)w+=h[strait::QUEUE+32*a+l]*y[102+l];
            u[a]=y[96+a]+.29f*w;
        }
        for(int j=0;j<16;j++){
            if(!t[j])continue;
            t[j]/=s;
            float *z=c+6*j;const float*r=h+strait::BASE+6*j;
            float a0=-1.e12f,den=0.f;
            for(int a=0;a<6;a++){
                z[a]=(r[a]>-40.f)?eta*(r[a]+u[a]):-1.e15f;
                a0=fmaxf(a0,z[a]);
            }
            for(int a=0;a<6;a++){z[a]=expf(z[a]-a0);den+=z[a];}
            for(int a=0;a<6;a++){z[a]/=den;total[a]+=t[j]*z[a];}
        }
        s=0.f;high=-1.e12f;
        for(int a=0;a<6;a++){
            p[a]=total[a]>0.f?logf(total[a])+eta*(h[1296+a]+.48f*y[272+a]):-1.e15f;
            high=fmaxf(high,p[a]);
        }
        for(int a=0;a<6;a++){p[a]=expf(p[a]-high);s+=p[a];}
        for(int a=0;a<6;a++)p[a]/=s;
    }
    CF int pick(int level){
        int chosen=0;float high=-1.f;
        for(int a=0;a<6;a++)if(p[a]>high)chosen=a,high=p[a];
        if(level<=0)return chosen;
        int top=chosen;int mask=1<<chosen;
        for(int j=0;j<level;j++){
            int other=-1;high=1.e-8f;
            for(int a=0;a<6;a++)if(!(mask&(1<<a))&&p[a]>high)other=a,high=p[a];
            if(other<0)return top;
            chosen=other;mask|=1<<other;
        }
        return chosen;
    }
    CF int select(float random){
        int a=0;while(a<5&&random>=p[a]){random-=p[a];++a;}
        return p[a]>1.e-12f?a:pick(0);
    }
    // g is the derivative w.r.t. the final 6 motion logits. Sum(g) is zero.
    CF void backward(const float*g,float eta,float *d){
        float adj[6];
        for(int a=0;a<6;a++){
            adj[a]=total[a]>1.e-22f?(g[a]/total[a]):0.f;
            d[96+a]=0.f;d[272+a]=.48f*eta*g[a];
        }
        for(int j=0;j<16;j++){
            d[j]=0.f;
            if(!t[j])continue;
            float *z=c+j*6,signal=0.f;
            for(int a=0;a<6;a++)signal+=z[a]*adj[a];
            d[j]=eta*t[j]*signal;
            for(int a=0;a<5;a++)d[96+a]+=eta*t[j]*z[a]*(adj[a]-signal);
        }
    }
};
}

