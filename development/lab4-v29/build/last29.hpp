#include "history29.hpp"
#include "finale29.inc"
PUBLIC int end29(int seed,int rows,int evaluation,const int*init,const int*actors,const float*temps,
                  const LateNet*net,const LateNet*anchor,float*obs,float*bias,float*record,int*counts,int frozen){
    n=1;rg.seed(seed);int used=0;
    float streams[2][400];int change[2];
    for(int b=0;b<rows;b++){
        int i=b%2,j=1-i,q=actors[b],start=used;
        if(b%4<2||evaluation){
            for(float&u:streams[i])u=rand25();
            change[i]=evaluation?0:(rg()%10<7?16+rg()%42:0);
        }
        auto& snap=frames29[init[b]];all[0]=snap.board;
        Finisher self=snap.memory;int t=snap.begin;
        const bool fixed=frozen&&b%4<2;
        while(t<400){
            float *x=obs+LENGTH29*used,*h=bias+NA*used,*r=record+18*used;
            self.features(all[0],i,t,x,h);
            bool prefix=false;
            int opt=((prefix||fixed)?anchor:net)->choose(x,h,rand25(),evaluation||fixed||prefix);
            int begin=t;
            fill(r,r+18,0.f);
            r[0]=opt;r[1]=t;r[2]=b;r[3]=!fixed&&!prefix;
            do{
                World z=all[0];int a=self.action(z,i,t,opt,t-begin);
                if(a<0){if(t>begin)break;a=4;}
                B acts[2],raw[2][NF];
                acts[i]=a;acts[j]=peers[q].sample(z,t,temps[b],j,streams[i][t]);
                move24(acts,raw[0]);t++;
                self.note(z,all[0],i,a,t);
                for(int k=0;k<2;k++){
                    auto v=raw[i^k];
                    r[5+4*k]+=v[2];r[6+4*k]+=v[3];r[7+4*k]+=v[4];r[8+4*k]+=v[5];
                }
                r[13]+=raw[i][7];r[14]+=raw[i][8];
                r[15]+=self.empty>=30;r[16]+=self.tail>=5;r[17]+=raw[j][8];
                if(self.interrupt(z,all[0],i,a,t-begin,opt))break;
            }while(t<400);
            r[4]=t-begin;used++;
        }
        counts[b]=used-start;
    }
    return used;
}
static Finisher lateTrial;
PUBLIC int testEnd29(const int*buf,int i,int t,int last,const LateNet*fn,float*x,float*h){
    World z{};z.pose[0]=buf[0];z.pose[1]=buf[1];z.hand[0]=buf[2];z.hand[1]=buf[3];z.stage[0]=buf[4];z.stage[1]=buf[5];
    for(int c=0;c<length;c++)z.stock[c]=B(buf[6+c]);
    if(last<0){lateTrial=Finisher{};pick=-1;lateTrial.initialize(z,i);}
    else{auto&old=all[0];lateTrial.note(old,z,i,last,t);if(pick>=0&&lateTrial.interrupt(old,z,i,last,t-begin25,pick))pick=-1;}
    all[0]=z;
    int a=pick<0?-1:lateTrial.action(z,i,t,pick,t-begin25);
    if(a>=0)return a;
    lateTrial.features(z,i,t,x,h);
    pick=fn->choose(x,h,0.f,true);begin25=t;a=lateTrial.action(z,i,t,pick,0);
    return 10*(1+pick)+(a<0?4:a);
}



#define forkmemory Finisher
#define equivalent same29
#define resume25 replay29
#define Fn LateNet
#define NIN LENGTH29
#include "resume25.h"
#undef NIN
#undef forkmemory
#undef Fn
#undef equivalent
#undef resume25
