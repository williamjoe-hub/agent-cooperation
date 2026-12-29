// Event based actor training. One OS process per simulator, training only.
#include "prefix25.h"
#include <cassert>
#include <numeric>
#include <algorithm>
using namespace std;
static mt19937 rg;
inline float rand25(){return float(rg()>>8)/float(1u<<24);}
template<int NX,int HY,int HZ,int NA> struct Policy25{
    float A[NX][HY],a[HY],B[HY][HZ],b[HZ],C[HZ][NA+1],c[NA+1];
    int choose(const float *x,const float*h,float draw,bool greedy)const{
        float m[HY],u[HZ],v[NA+1];
        memcpy(m,a,sizeof a);memcpy(u,b,sizeof b);memcpy(v,c,sizeof c);
        for(int j=0;j<NX;j++)if(x[j])for(int k=0;k<HY;k++)m[k]+=x[j]*A[j][k];
        for(int j=0;j<HY;j++){float s=tanhf(m[j]);for(int k=0;k<HZ;k++)u[k]+=s*B[j][k];}
        for(int j=0;j<HZ;j++){float s=tanhf(u[j]);for(int k=0;k<NA;k++)v[k]+=s*C[j][k];}
        float top=-1e8f;int choice=-1;
        for(int k=0;k<NA;k++){v[k]+=h[k];if(v[k]>top)choice=k,top=v[k];}
        if(greedy)return choice;
        float total=0;
        for(int k=0;k<NA;k++){total+=expf(v[k]-top);v[k]=total;}
        for(int k=0;k<NA;k++)if(draw*total<v[k])return k;
        return choice;
    }
};
template<int NX,int NA,int Y,class Policy,class Memory> int playMany(
        int seed,int batches,int greedy,const int* init,const int* partner,const float* temps,
        const Policy* fn,float*obs,float*hints,float*roll,int*counts){
    int used=0;rg.seed(seed);n=1;
    for(int j=0;j<batches;j++){
        reset24(init+2*j);
        int t=0,i=j%2,q=partner[j],start=used;
        Memory m;m.initialize(all[0],i);

        // Play the current policy to a random point or the first real stall.
        // The observation history is retained. Only the continuation is updated.
        if(!greedy && rand25()<.84f){
            int limit=22+rg()%218;
            int no_event=0,no_move=0,bumps=0,bad_count=0;
            while(t<limit){
                int at=t;
                float x[NX+8],h[NA];
                int d=m.features(all[0],i,t,x,h);
                if(d>NX)return -d;
                fill(x+d,x+NX,0.f);
                int opt=fn->choose(x,h,rand25(),rand25()<.86f);
                bool stuck=false;
                while(t<limit){
                    World z=all[0];int a=m.action(z,i,t,opt,t-at);
                    if(a<0){if(t>at)break;else a=4;}
                    B acts[2],raw[2][NF];
                    if(rand25() < .008f)a=rg()%5;
                    acts[i]=a;
                    acts[1-i]=q>=0?peers[q].sample(z,t,temps[j],1-i,rand25()):m.partner(z,1-i,t,-q);
                    move24(acts,raw[0]);t++;m.note(z,all[0],i,a,t);
                    bool task=false;
                    for(auto&vec:raw)task|=vec[2]||vec[4]||vec[5];
                    no_event=task?0:no_event+1;
                    no_move=all[0].pose[1-i]/4==z.pose[1-i]/4?no_move+1:0;
                    bumps=raw[i][8]?bumps+1:0;
                    if(t>=13&&(no_event>=24||no_move>=11||bumps>=3)){
                        bad_count++;
                        if(rand25()<.43f||(no_event>42&&bad_count>=6)){stuck=true;break;}
                    }
                    if(m.interrupt(z,all[0],i,a,t-at,opt))break;
                }
                if(stuck)break;
            }
        }
        while(t<400){
            float *f=obs+NX*used,*h=hints+NA*used,*y=roll+Y*used;
            int d=m.features(all[0],i,t,f,h);
            if(d>NX)return -d;
            fill(f+d,f+NX,0.f);
            int opt=fn->choose(f,h,rand25(),greedy);
            int begin=t;
            fill(y,y+Y,0.f);
            y[0]=opt;y[1]=t;y[2]=j;y[3]=q;
            while(t<400){
                World z=all[0];
                int a=m.action(z,i,t,opt,t-begin);
                if(a<0){if(t>begin)break;else a=4;}
                B acts[2],raw[2][NF];
                acts[i]=a;
                int b=q>=0?peers[q].sample(z,t,temps[j],1-i,rand25()):m.partner(z,1-i,t,-q);
                acts[i^1]=b;
                move24(acts,raw[0]);
                t++;
                m.note(z,all[0],i,a,t);
                for(int side=0;side<2;side++){
                    auto v=raw[i^side];
                    int id=5+4*side;
                    y[id]+=v[2];y[id+1]+=v[3];y[id+2]+=v[4];y[id+3]+=v[5];
                }
                y[13]+=raw[i][7];y[14]+=raw[i][8];y[15]+=raw[i][6];
                if(m.interrupt(z,all[0],i,a,t-begin,opt))break;
            }
            y[4]=t-begin;used++;
        }
        counts[j]=used-start;
    }
    return used;
}
#define EXEC25(NX,HY,HZ,NA,Y,Mem) \
using Fn=Policy25<NX,HY,HZ,NA>;\
PUBLIC int roll25(int seed,int batches,int greedy,const int* init,const int* partner,const float* temps, \
        const Fn* fn,float*obs,float*hints,float*roll,int*counts){\
     return playMany<NX,NA,Y,Fn,Mem>(seed,batches,greedy,init,partner,temps,fn,obs,hints,roll,counts);\
}\
static Mem live; static int pick=-1,begin25; \
PUBLIC int trace25(const int*buf,int i,int t,int last,const Fn*fn,float draw,int greedy,float*x,float*h){\
    World z{};z.pose[0]=buf[0];z.pose[1]=buf[1];z.hand[0]=buf[2];z.hand[1]=buf[3];z.stage[0]=buf[4];z.stage[1]=buf[5];\
    for(int c=0;c<length;c++)z.stock[c]=B(buf[6+c]);\
    if(last<0){live=Mem{};pick=-1;live.initialize(z,i);}\
    else{auto&old=all[0];live.note(old,z,i,last,t);if(pick>=0&&live.interrupt(old,z,i,last,t-begin25,pick))pick=-1;}\
    all[0]=z;\
    int a=pick<0?-1:live.action(z,i,t,pick,t-begin25);\
    if(a>=0)return a;\
    int d=live.features(z,i,t,x,h);if(d>NX)return -d;fill(x+d,x+NX,0.f);\
    pick=fn->choose(x,h,draw,greedy);begin25=t;a=live.action(z,i,t,pick,0);\
    return 10*(1+pick)+(a<0?4:a);\
}
