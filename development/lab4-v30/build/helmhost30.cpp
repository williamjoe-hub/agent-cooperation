#include "partner.h"
#include "pier30.h"
using namespace pier;

#include "helm30.h"
namespace helmscore {
struct Model{
    float A[1024][128],a[128],B[128][96],b[96],C[96][48],c[48];
    int choose(const float*x,const float*h,float*score)const{
        float r[128],s[96],y[48],mass[6];
        memcpy(r,a,sizeof r);memcpy(s,b,sizeof s);memcpy(y,c,sizeof y);
        for(int j=0;j<1024;j++){
            if(!x[j])continue;
            for(int k=0;k<128;k++)r[k]+=A[j][k]*x[j];
        }
        for(int j=0;j<128;j++){
            float z=tanhf(r[j]);
            for(int k=0;k<96;k++)s[k]+=B[j][k]*z;
        }
        for(int j=0;j<96;j++){
            float v=tanhf(s[j]);
            for(int k=0;k<48;k++)y[k]+=C[j][k]*v;
        }
        return helm::aggregate(y,h,score,mass);
    }
};
}
using Model30=helmscore::Model;

PUBLIC void setup25(){chart24();}
PUBLIC int build_routes(int*g){
    std::fill(g+PAD,g+PAD+L*T*L,90+(4<<7));
    for(int block=0;block<L;block++){
        if(block&&g[16+block]!=7)continue;
        for(int s=0;s<T;s++){
            if(g[16+s/4]!=7||s/4==block)continue;
            int *out=g+PAD+(block*T+s)*L;
            int q[T],d[T]={},f[T];
            q[0]=s;d[s]=1;f[s]=5;int len=1;
            for(int j=0;j<len;j++){
                int u=q[j],c=cell(g,u);
                if(c<0||c>=L)return -1;
                if(g[16+c]!=7&&(out[c]&127)==90)out[c]=d[u]+(f[u]<<7)+(u<<10);
                for(int a=0;a<4;a++){
                    int v=go(g,u,a);
                    if(v/4==block||d[v])continue;
                    d[v]=d[u]+1;f[v]=j?f[u]:a;q[len++]=v;
                }
            }
        }
    }
    return sizeof(Scene);
}
PUBLIC int local30(const int*g,int size,const int*poses,const int*action,float*x,float*prior,int*target,int*out){
    for(int b=0;b<size;b++){
        Scene z{};z.init(poses[3*b],poses[3*b+1],poses[3*b+2]);
        for(int t=0;t<400;t++){
            int n=b*400+t;
            int *cells=target+16*n;
            helm::encode(g,z,x+1024*n,prior+40*n,cells);
            for(int j=0;j<16;j++)out[n*16+j]=int(prior[n*40+16+j]);
            int u,v,r,h;z.tick(g,action[2*n],action[2*n+1],u,v,r,h);
        }
    }
    return 0;
}
PUBLIC int replay30(const int*g,int size,const int16_t*meta,const float *draws,const int16_t*trace,
    const Model30*fn,int16_t*res,int start,int mix,int16_t*view){
    n=1;int norm0=0;
    for(int b=0;b<size;b++){
        int i=meta[3*b],j=i^1,k=meta[3*b+1],cut=start<0?meta[3*b+2]:start;
        const int16_t *log=trace+24*400*b;int poses[2];poses[i]=log[0];poses[j]=log[1];
        reset24(poses);Scene z{};z.init(poses[i],poses[j],i);
        int count=0,miss=0,jams=0,gap=0,choices=0,hits=0;
        for(int t=0;t<400;t++){
            World &w=all[0];auto f=log+24*t;
            if(z.p[0]!=w.pose[i]||z.p[1]!=w.pose[j]||z.h[0]!=w.hand[i]||z.h[1]!=w.hand[j]||
                   z.timer[0]!=w.stage[pot[g[3]]]||z.timer[1]!=w.stage[pot[g[4]]]||memcmp(w.stock,z.stock,length)!=0)return -1000-t;
            if(t<=cut&&(z.p[0]!=f[0]||z.p[1]!=f[1]||z.h[0]!=f[2]||z.h[1]!=f[3]||z.timer[0]!=f[4+pot[g[3]]]||z.timer[1]!=f[4+pot[g[4]]]))return -t-1;
            int a=f[6],r=peers[k].sample(w,t,1.f,j,draws[400*b+t]);
            if(t<cut){miss+=r!=f[7];r=f[7];}
            else{
                float x[1024],h[40],score[6];int cells[16];helm::encode(g,z,x,h,cells);
                int best=fn->choose(x,h,score);choices++;
                if(mix){
                    bool bad=z.stagnant>=2&&z.stagnant%3==2;
                    int v=go(g,z.p[0],best)/4;
                    if((bad||(z.dry>=27&&(z.dry+1)%7==0))&&(mix!=2||z.blocked[0]||v==z.p[0]/4)){
                        score[best]=-80.f;
                        int next=max_element(score,score+6)-score;
                        if(score[next]>-50.f)best=next;
                    }
                }
                a=best;
            }
            if(view){auto y=view+(400*b+t)*5;y[0]=a;y[1]=r;y[2]=z.macro;y[3]=z.goal;y[4]=count;}
            int fed,plated,sold,hit;z.tick(g,a,r,fed,plated,sold,hit);
            B raw[2][NF],u[2];u[i]=a;u[j]=r;move24(u,raw[0]);
            count+=sold;jams+=hit;gap=max(gap,z.dry);hits+=z.dry>28;
        }
        auto u=res+6*b;u[0]=count;u[1]=jams;u[2]=gap;u[3]=choices;u[4]=hits;u[5]=miss;norm0+=miss;
    }
    return norm0;
}
