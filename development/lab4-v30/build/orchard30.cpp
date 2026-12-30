// Paired CPU replay on six development partners. Never used for training.
#ifdef EPISODIC
#include "wakehost30.cpp"
#define FULL_INPUT 1408
#else
#include "straithost30.cpp"
#define FULL_INPUT 1088
#endif
#include "mingle30.h"
namespace orchard {
struct Partner {
    float kind,temp;
    float A[151][88],a[88],B[88][64],b[64],C[64][22],c[22];
    int sample(const int*g,Scene&z,float u)const {
        if(u<0.f)return -1-int(u);
        float x[151],y[88],v[64],w[22];int menu[22];
        int code=int(kind);
        mingle::collect(g,z,code,x,menu);
        std::memcpy(y,a,sizeof y);std::memcpy(v,b,sizeof v);std::memcpy(w,c,sizeof w);
        for(int j=0;j<(code==1?151:118);j++)if(x[j])for(int k=0;k<88;k++)y[k]+=A[j][k]*x[j];
        for(int j=0;j<88;j++)if(y[j]>0)for(int k=0;k<64;k++)v[k]+=B[j][k]*y[j];
        for(int j=0;j<64;j++)if(v[j]>0)for(int k=0;k<22;k++)w[k]+=C[j][k]*v[j];
        int count=code==1?6:22;
        float top=-1.e9;
        for(int j=0;j<count;j++){
            if(code!=1&&j<6&&j!=4)w[j]-=2.7f;
            if(code!=1&&menu[j]<0)w[j]=-1.e8f;
            top=std::max(top,w[j]);
        }
        float total=0;
        for(int j=0;j<count;j++)total+=(w[j]=expf((w[j]-top)/temp));
        u*=total;
        for(int j=0;j<count;j++){
            if(u<w[j]||j==count-1)return code==1?j:menu[j];
            u-=w[j];
        }
        return 4;
    }
};
}
PUBLIC int orchard30(const int*g,int size,const int16_t*meta,const float *draws,const int16_t*trace,
        const orchard::Partner*peers0,const Model30*fn,int16_t*res,int start,int mix,int16_t*view) {
    int misses=0;
    for(int b=0;b<size;b++){
        int i=meta[3*b],mate=meta[3*b+1],cut=std::max(start,int(meta[3*b+2]));
        auto log=trace+24*400*b;
        Scene z{};z.init(log[0],log[1],i);
#ifdef EPISODIC
        wake::Memory past{};past.begin(g,z);
#endif
        int count=0,miss=0,jams=0,stuck=0,choices=0,hits=0;
        for(int t=0;t<400;t++){
            auto f=log+24*t;
            if(t<=cut&&(z.p[0]!=f[0]||z.p[1]!=f[1]||z.h[0]!=f[2]||z.h[1]!=f[3]||z.timer[0]!=f[4+g[347]]||z.timer[1]!=f[5-g[347]]))return -t-1;
            int a=f[6],r=peers0[mate].sample(g,z,draws[400*b+t]);
            if(t<cut){miss+=r!=f[7];r=f[7];}
            else if(strait::pending(g,z))a=z.action(g);
            else{
                float x[FULL_INPUT],h[1312];int cells[16];
                strait::describe(g,z,x,h,cells);
#ifdef EPISODIC
                past.describe(g,z,x,cells);
#endif
                int best=fn->choose(x,h,z.macro,&a);
                if(z.macro<0){
                    if(mix&&((z.stagnant>=3&&z.stagnant%4==3)||(z.dry>=29&&z.dry%5==0))){
                        h[best]=-100.f;int altMove=a;
                        int alt=fn->choose(x,h,-1,&altMove);
                        if(h[alt]>-40.f)best=alt,a=altMove;
                    }
                    z.macro=best;z.goal=cells[best];z.began=t;choices++;
                }
            }
            if(view){auto y=view+2*(400*b+t);y[0]=a;y[1]=r;}
#ifdef EPISODIC
            past.watch(g,z);int q=z.p[1],old=z.h[1];
#endif
            int fed,plated,sold,hit;z.tick(g,a,r,fed,plated,sold,hit);
#ifdef EPISODIC
            past.finish(g,z,q,old);
#endif
            count+=sold;jams+=hit;stuck=max(stuck,z.dry);hits+=z.dry>28;
        }
        auto u=res+6*b;u[0]=count;u[1]=jams;u[2]=stuck;u[3]=choices;u[4]=hits;u[5]=miss;misses+=miss;
    }
    return misses;
}
