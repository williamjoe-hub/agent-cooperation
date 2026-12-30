#include "partner.h"
#include "junctionscene30.h"
using namespace pier;
#include "junction30.h"
#include "strait30.h"
#include "wake30.h"
#include "odyssey30.h"
#include "almanac30.h"
#include "lighthouse30.h"
PUBLIC int weights30(const float*p,int size){
    if(size*4!=sizeof(lighthouse::Params))return -1;
    memcpy(&lighthouse::forecast,p,sizeof(lighthouse::Params));return 0;
}
struct Model30{
    float A[1664][192],a[192],B[192][96],b[96],C[96][256],c[256];
    int choose(const float*x,const float*h,int fixed,int*motion)const{
        float m[192],u[96],y[256];
        memcpy(m,a,sizeof a);memcpy(u,b,sizeof b);memcpy(y,c,sizeof c);
        for(int j=0;j<1664;j++)if(x[j])for(int k=0;k<192;k++)m[k]+=x[j]*A[j][k];
        for(int j=0;j<192;j++){float s=tanhf(m[j]);for(int k=0;k<96;k++)u[k]+=s*B[j][k];}
        for(int j=0;j<96;j++){float s=tanhf(u[j]);for(int k=0;k<256;k++)y[k]+=s*C[j][k];}
        odyssey::apply(y);
        float top=-1.e8f;int sel=-1;
        for(int j=0;j<16;j++){float score=jun::evaluate(y,h,j);if(score>top)sel=j,top=score;}
        if(fixed>=0)sel=fixed;
        *motion=strait::greedy(y,h,sel);return sel;
    }
};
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
        wake::Memory past{};past.begin(g,z);lighthouse::Memory learner{};
        for(int t=0;t<400;t++){
            int n=b*400+t;
            z.macro=-1;int *cells=target+16*n;
            strait::describe(g,z,x+1664*n,prior+1312*n,cells);past.describe(g,z,x+1664*n,cells);learner.update(g,z);memcpy(x+1664*n+1408,learner.out,1024);
            z.macro=-1;for(int j=0;j<16;j++){z.macro=j;z.goal=cells[j];out[n*16+j]=z.action(g);}
            z.macro=-1;z.goal=-1;int u,v,r,h;past.watch(g,z);int q=z.p[1],old=z.h[1];z.tick(g,action[2*n],action[2*n+1],u,v,r,h);past.finish(g,z,q,old);
        }
    }
    return 0;
}
#include "portico30.h"
PUBLIC int replay30(const int*g,int size,const int16_t*meta,const float *draws,const int16_t*trace,
    const Model30*fn,int16_t*res,int start,int mix,int16_t*view){
    Portico::build(g);
    n=1;int norm0=0;
    for(int b=0;b<size;b++){
        int i=meta[3*b],j=i^1,k=meta[3*b+1],cut=start<0?meta[3*b+2]:start;
        const int16_t *log=trace+24*400*b;int poses[2];poses[i]=log[0];poses[j]=log[1];
        reset24(poses);Scene z{};z.init(poses[i],poses[j],i);
        wake::Memory past{};past.begin(g,z);lighthouse::Memory learner{};
        int count=0,miss=0,jams=0,gap=0,choices=0,hits=0;
        for(int t=0;t<400;t++){
            World &w=all[0];auto f=log+24*t;
            if(z.p[0]!=w.pose[i]||z.p[1]!=w.pose[j]||z.h[0]!=w.hand[i]||z.h[1]!=w.hand[j]||
                   z.timer[0]!=w.stage[pot[g[3]]]||z.timer[1]!=w.stage[pot[g[4]]]||memcmp(w.stock,z.stock,length)!=0)return -1000-t;
            if(t<=cut&&(z.p[0]!=f[0]||z.p[1]!=f[1]||z.h[0]!=f[2]||z.h[1]!=f[3]||z.timer[0]!=f[4+pot[g[3]]]||z.timer[1]!=f[4+pot[g[4]]]))return -t-1;
            int a=f[6],r=peers[k].sample(w,t,1.f,j,draws[400*b+t]);
            learner.update(g,z);
            if(t<cut){miss+=r!=f[7];r=f[7];}
            else{
                if(strait::pending(g,z))a=z.action(g);
                else{
                    float x[1664],h[1312];int cells[16];strait::describe(g,z,x,h,cells);past.describe(g,z,x,cells);memcpy(x+1408,learner.out,1024);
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
            }
            if(t>=cut)a=Portico::intervene(g,z,a,mix);
            if(view){auto y=view+(400*b+t)*5;y[0]=a;y[1]=r;y[2]=z.macro;y[3]=z.goal;y[4]=count;}
            int fed,plated,sold,hit;past.watch(g,z);int q=z.p[1],old=z.h[1];z.tick(g,a,r,fed,plated,sold,hit);past.finish(g,z,q,old);
            B raw[2][NF],u[2];u[i]=a;u[j]=r;move24(u,raw[0]);
            count+=sold;jams+=hit;gap=max(gap,z.dry);hits+=z.dry>28;
        }
        auto u=res+6*b;u[0]=count;u[1]=jams;u[2]=gap;u[3]=choices;u[4]=hits;u[5]=miss;norm0+=miss;
    }
    return norm0;
}
