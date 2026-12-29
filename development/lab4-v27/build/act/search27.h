// Train with full-information simulated action values, never compute with partner data at inference.
using PlayMem=forkmemory;
#include "pairplay26.h"
namespace mentor27 {
using namespace pairs26;
// Evaluate multiple terminal times to reduce the arbitrary choice of cutoff when a pot is halfway done.
float completion(Stepper w,int i,int t,int q,float temp,int first,const Fn*net,int span,float*noise,float*draw,bool greedy,int mode,float& delivered){
    int finish=min(400,t+span);
    float price=1.f,v=0.f,area=0.f,sum=0.f;
    delivered=0.f;
    for(int j=t;j<finish;j++){
        int u=j==t?w.force(all[0],i,j,first):w.next(all[0],i,j,net,draw[j],greedy);
        float inc=w.one(i,j,u,q,noise[j],temp,delivered);
        v+=price*inc;
        price*=.9968f;
        if(j+1==finish||((j+1-t)%6==0 && j-t>=span/3 && mode!=1)){
            float reward=v+price*stock(all[0],j+1);
            float lam=j+1==400?32.f:j+1==finish?1.9f:float(j+1-t)/span;
            area+=reward*lam;sum+=lam;
        }
    }
    return area/sum;
}
}
PUBLIC int search27(int seed,int rows,int horizon,int count,int widthK,int mode,float explore,
                   const int*init,const int*ids,const float*temps,const Fn*net,
                   float*obs,float*hints,float*vals,int*info,int*orders){
    using namespace pairs26;
    n=1;rg.seed(seed);int used=0;
    for(int j=0;j<rows;j++){
        int i=j%2,q=ids[j],base=used;
        reset24(init+j*2);
        Stepper s;s.m.initialize(all[0],i);
        float score=0.f,noise[400],draw[400];
        for(int k=0;k<400;k++){noise[k]=rand25();draw[k]=rand25();}
        bool greedy=rand25()>=explore;
        int gap=340/count,after=8+rg()%max(2,gap);
        for(int t=0;t<400;t++){
            int a=s.go(all[0],i,t);
            if(a<0){
                float x[NIN+32],h[NA];int nx=s.m.features(all[0],i,t,x,h);
                if(nx>NIN)return -2000;
                fill(x+nx,x+NIN,0.f);
                int top=net->choose(x,h,0.f,true);
                int real=greedy?top:net->choose(x,h,draw[t],false);
                if(t>=after&&used-base<count&&t<=398){
                    int choices[NA]={top};int k=1;
                    float available[NA];
                    for(int z=0;z<NA;z++)available[z]=h[z];
                    available[top]=-1e4f;
                    int span=max(14,horizon+int(rg()%25)-12);
                    // Prioritize distinct useful interactions, also include actions under-explored by the actor.
                    while(k<widthK){
                        int next=net->choose(x,available,rand25(),k==1);
                        if(available[next]<-40.f)break;
                        if(k>=2&&rand25()<.62f){
                            int pick=-1;float best=-1.e4f;
                            for(int r=0;r<NA;r++)if(available[r]>-40.f){
                                float rank=rand25()+.14f*available[r]+(r<12?.44f:0.f);
                                if(rank>best)best=rank,pick=r;
                            }
                            if(pick>=0)next=pick;
                        }
                        if(k>=2 && available[next]<-4.5f && next>=12)break;
                        choices[k++]=next;available[next]=-1e4f;
                    }
                    if(k>1){
                        World before=all[0];
                        float* v=vals+used*NA;
                        fill(v,v+NA,-1.e4f);
                        float y=-1.e5f;int which=top;
                        bool deterministic=rand25()<.86f;
                        for(int m=0;m<k;m++){
                            int b=choices[m];float delivered;
                            all[0]=before;
                            v[b]=mentor27::completion(s,i,t,q,temps[j],b,net,span,noise,draw,deterministic,mode,delivered);
                            if(v[b]>y)y=v[b],which=b;
                        }
                        all[0]=before;
                        memcpy(obs+used*NIN,x,NIN*sizeof(float));
                        memcpy(hints+used*NA,h,NA*sizeof(float));
                        int* r=info+used*6;
                        r[0]=t;r[1]=q;r[2]=i;r[3]=top;r[4]=which;r[5]=k;
                        used++;
                        if(rand25()<.21f)real=which;
                        after=t+max(3,gap+int(rg()%9)-4);
                    }else after=t+2;
                }
                a=s.force(all[0],i,t,real);
            }
            s.one(i,t,a,q,noise[t],temps[j],score);
        }
        orders[j]=int(score);
    }
    return used;
}

