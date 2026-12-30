// Geometry-independent version. The partner model is trained on separate maps.
// Compiled for local training only. The NumPy deployment is in history29.py and route29.py.
#include "lantern28.cpp"
constexpr int NX29=NIN+128;
using Net29=Policy25<NX29,80,48,NA>;
struct Profile29:Seer {
    // A 4x12 table conditioned on the other cook's inventory before acting.
    int rates[4][12]={}, lastEvent[4]={},prev=-1;
    int station[2][2][4]={};
    float recent[4][12]={};
    void note(const World& x,const World& z,int i,int a,int t){
        Seer::note(x,z,i,a,t);
        int j=1-i, h=x.hand[j], y=z.hand[j], u=x.pose[j],v=z.pose[j];
        int category=kind27(h),cell=u/4+offset[u%4],moved=u/4!=v/4;
        int close=abs(u/4%width-x.pose[i]/4%width)+abs(u/4/width-x.pose[i]/4/width);
        int change=h!=y;
        int code=change?board[cell]==2?1:board[cell]==8?2:3:0;
        int low=0,hi=0;
        for(int l=0;l<n_pots;l++){low+=x.stage[l]>20;hi+=x.stage[l]<=20;}
        bool f[]={true,bool(moved),bool(moved&&v/4==prev),bool(close<3),bool(u==v&&!change),bool(change),
                  code==1,code==2,code==3,low>0,hi>0,bool(x.hand[i]==h)};
        for(int k=0;k<4;k++)for(int l=0;l<12;l++){
            recent[k][l]*=.981f;
            if(k==category&&f[l]){rates[k][l]++;recent[k][l]+=1.f;}
        }
        if(moved)prev=u/4;
        if(change)lastEvent[category]=t;
        for(int k=0;k<2;k++){
            int id=i^k, c=x.pose[id]/4+offset[x.pose[id]%4];
            if(x.hand[id]==z.hand[id])continue;
            if(board[c]==8)station[k][pot[c]][x.hand[id]==5]++;
            if(board[c]==2)station[k][x.hand[id]==1][2+(x.hand[id]==5||z.hand[id]==5)]++;
        }
    }
    int features(const World&z,int i,int t,float*x,float*h){
        Seer::features(z,i,t,x,h);
        int n=NIN;
        for(int k=0;k<4;k++)for(int l=0;l<12;l++){
            float r=(l==0?float(t):rates[k][0])+10.f;
            float w=(l==2||l>=5&&l<=8)?5.5f:1.6f;
            x[n++]=min(2.f,rates[k][l]*w/r);
            float rr=(l==0?50.f:recent[k][0])+6.f;
            x[n++]=min(2.f,recent[k][l]*w/rr);
        }
        for(int k=0;k<4;k++){
            x[n++]=lastEvent[k]==0;
            x[n++]=min(1.f,(t-lastEvent[k])*.0125f);
            x[n++]=rates[k][0]>=24&&rates[k][5]==0;
            x[n++]=rates[k][0]>=16&&3*rates[k][1]<rates[k][0];
        }
        for(auto &s:station)for(auto &a:s)for(int count:a)x[n++]=min(1.7f,44.f*count/(t+31.f));
        assert(n==NX29);
        return n;
    }
};
// Counterpart randomness is common within each pair. The first roll in each pair can
// be the frozen policy so that adverse starts can be identified independent of return.
PUBLIC int train29(int seed,int rows,int evaluation,const int*init,const int*actors,const float*temps,
                  const Net29*net,const Net29*anchor,float*obs,float*bias,float*record,int*counts,int frozen){
    n=1;rg.seed(seed);int used=0;
    float streams[2][400];int change[2];
    for(int b=0;b<rows;b++){
        int i=b%2,j=1-i,q=actors[b],start=used;
        if(b%4<2||evaluation){
            for(float&u:streams[i])u=rand25();
            change[i]=evaluation?0:(rg()%10<7?16+rg()%42:0);
        }
        reset24(init+2*b);
        Profile29 self;self.initialize(all[0],i);int t=0;
        const bool fixed=frozen&&b%4<2;
        while(t<400){
            float *x=obs+NX29*used,*h=bias+NA*used,*r=record+18*used;
            self.features(all[0],i,t,x,h);
            bool prefix=t<change[i];
            int opt=((prefix||fixed)?anchor:net)->choose(x,h,rand25(),evaluation||fixed||prefix);
            int begin=t;
            fill(r,r+18,0.f);
            r[0]=opt;r[1]=t;r[2]=b;r[3]=!fixed&&!prefix;
            do{
                World z=all[0];int a=self.action(z,i,t,opt,t-begin);
                if(a<0){if(t>begin)break;a=4;}
                B acts[2],raw[2][NF];
                acts[i]=a;acts[j]=mixed26(q,z,t,temps[b],j,streams[i][t]);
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
static Profile29 trial;
PUBLIC int check29(const int*buf,int i,int t,int last,const Net29*fn,float*x,float*h){
    World z{};z.pose[0]=buf[0];z.pose[1]=buf[1];z.hand[0]=buf[2];z.hand[1]=buf[3];z.stage[0]=buf[4];z.stage[1]=buf[5];
    for(int c=0;c<length;c++)z.stock[c]=B(buf[6+c]);
    if(last<0){trial=Profile29{};pick=-1;trial.initialize(z,i);}
    else{auto&old=all[0];trial.note(old,z,i,last,t);if(pick>=0&&trial.interrupt(old,z,i,last,t-begin25,pick))pick=-1;}
    all[0]=z;
    int a=pick<0?-1:trial.action(z,i,t,pick,t-begin25);
    if(a>=0)return a;
    trial.features(z,i,t,x,h);
    pick=fn->choose(x,h,0.f,true);begin25=t;a=trial.action(z,i,t,pick,0);
    return 10*(1+pick)+(a<0?4:a);
}


#define forkmemory Profile29
#undef equivalent
#define equivalent same29
#define resume25 replay29
#define Fn Net29
#define NIN NX29
#include "resume25.h"
#undef NIN
#undef forkmemory
#undef Fn
#undef equivalent
#undef resume25
