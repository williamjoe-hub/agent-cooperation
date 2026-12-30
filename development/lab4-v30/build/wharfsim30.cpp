// Independent rollouts forked after a shared prefix. Only used in local experiments.
#include "prefix25.h"
PUBLIC void setup25(){chart24();}
static inline int handid(int h){return h==9?3:h>>1;}
static inline int timeid(int t){return t-(t>20);}
PUBLIC int play30(int size,const int16_t *meta,const float *draws,const int16_t *trace,
   const int *si,const int *qi,int nv,int nt,const B *policy,int states,
   const int *layer,int16_t *res,int start,int32_t *visits,int active,int ns,const int *boxes,int seed){
    std::mt19937 rng(seed);
    int norm=0;n=1;
    for(int b=0;b<size;b++){
        int i=meta[3*b],j=i^1,k=meta[3*b+1],cut=start<0?meta[3*b+2]:start;
        const int16_t *data=trace+b*400*24;
        int p[2];p[i]=data[0];p[j]=data[1];
        reset24(p);
        int sum=0,miss=0,jams=0,idle=0,peak=0,rare=0,seats=0,count=0;
        for(int t=0;t<400;t++){
            const auto f=data+24*t;
            World& z=all[0];
            if(t<=cut&&(z.pose[i]!=f[0]||z.pose[j]!=f[1]||z.hand[i]!=f[2]||z.hand[j]!=f[3]||z.stage[0]!=f[4]||(nt>23&&z.stage[1]!=f[5])))return -t-1;
            int move=f[6],part=peers[k].sample(z,t,1.f,j,draws[b*400+t]);
            if(t<cut){miss+=part!=f[7];part=f[7];}
            else {
                int row=si[z.pose[i]]*nv+qi[z.pose[j]];
                row=(row*4+handid(z.hand[i]))*4+handid(z.hand[j]);
                int storage=0;
                int stride=1;
                for(int a=0;a<ns;a++){
                    int v=z.stock[boxes[a]];
                    storage+=(v==3?1:v==5?2:0)*stride;
                    stride*=3;
                }
                int loc=active==3?timeid(z.stage[0])+timeid(z.stage[1])*23:timeid(z.stage[active>>1]);
                row=row*nt+loc+storage*(nt/stride);
                if(row>=states||row<0)return -1000;
                int key=row+layer[400-t]*states;
                if(visits)visits[b*400+t]=key;
                B c=policy[key];
                move=c&7;if(move>5)return -1001;
                float r=float(rng()>>8)*5.96046447754e-8f;
                if(seed>0&&((b%3==1&&r<(t<40?.19f:.030f))||(b%3==2&&r<(t<22?.46f:.006f))))move=rng()%6;
                rare+=(c>>3)<=1;
                seats+=count>0;
            }
            B a[2],raw[2][NF];
            a[i]=move;a[j]=part;
            move24(a,raw[0]);
            sum+=raw[0][5]+raw[1][5];jams+=raw[i][8];
            for(int u=0;u<2;u++)count+=raw[u][7]-raw[u][6];
            bool work=raw[0][2]||raw[1][2]||raw[0][4]||raw[1][4]||raw[0][5]||raw[1][5];
            idle=work?0:idle+1;peak=max(peak,idle);
        }
        int16_t *y=res+6*b;y[0]=sum;y[1]=jams;y[2]=peak;y[3]=seats;y[4]=rare;y[5]=miss;
        norm+=miss;
    }
    return norm;
}
