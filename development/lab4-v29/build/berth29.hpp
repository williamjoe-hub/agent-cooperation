// Learn counter exchanges with a timing window per transfer and per shelf.
#include "coast25.cpp"
constexpr int NX29=432;
using Net29=Policy25<NX29,80,48,NA>;
struct Profile29:Bay{
    int near[7]={}, seen[7]={}, ownput[7]={}, took[7]={}, away[7]={}, posted[7]={}, eta[7]={};
    int lastFrom[2]={-1,-1}, delay[2]={}, served[2]={}, edge[2]={}, plateTime=0,foodTime=0;
    int empty=0,tail=0;
    void note(const World&x,const World&z,int i,int a,int t){
        int carry=memo.hold[1]+1;
        Bay::note(x,z,i,a,t);
        int j=i^1, u=x.pose[j],v=z.pose[j],c=u/4+offset[u%4],p=x.pose[i]/4+offset[x.pose[i]%4];
        int h=x.hand[j],g=z.hand[j];
        if(h!=g&&g==3)foodTime=t;
        if(h!=g&&g==5)plateTime=t;
        tail=x.pose[i]==z.pose[i]&&x.hand[i]==z.hand[i]?tail+1:0;
        empty=memo.since;
        auto prev=paths(u);auto cur=paths(v);
        for(int r=0;r<rows;r++){
            int cell=shelf[r],d=cur[cell].d,px=prev[cell].d;
            near[r]+=d<=3;seen[r]+=d<=1;
            eta[r]=clamp(eta[r]-(eta[r]>0)+(eta[r]<0)+3*((px>d)-(px<d)),-12,12);
            if(x.hand[i]!=z.hand[i]&&p==cell&&z.hand[i]==1)ownput[r]=t;
            if(z.stock[cell]&&!x.stock[cell])posted[r]=t;
            if(z.stock[cell]&&d>4)away[r]++;
            else away[r]=0;
            if(c==cell&&h!=g){
                int slot=(h==5||g==5);
                lastFrom[slot]=r;
                if(!side||h==1){
                    edge[slot]++;delay[slot]+=min(36,side?t-ownput[r]:carry);
                    if(h==1)took[r]++;
                }
                served[slot]++;
            }
        }
    }
    int features(const World&z,int i,int t,float*x,float*h){
        int n=Bay::features(z,i,t,x,h);
        fill(x+n,x+NX29,0.f);n=NIN;
        int j=1-i,g=z.hand[j],u=z.hand[i];
        auto mine=paths(z.pose[i]),theirs=paths(z.pose[j]);
        for(int m=0;m<7;m++){
            int c=target[m];
            if(c<0){n+=16;continue;}
            int r=c/width-1;
            int d=mine[c].d,e=theirs[c].d;
            int v=z.stock[c],obj=(v?v:side?u:g);
            int a=obj==5?1:0;
            auto add=[&](float y){x[n++]=y;};
            add(min(1.5f,near[r]*5.f/(t+16)));add(min(1.5f,seen[r]*13.f/(t+16)));
            add(eta[r]/9.f);add(eta[r]>1&&e<=3);add(lastFrom[a]==r);add(lastFrom[1-a]==r);
            add((took[r]+.5f)/(1.f+gets[r][0]+gets[r][1]+sends[r][0]+sends[r][1]));
            add(away[r]>9);add(away[r]>22);add(v&&t-posted[r]>25);
            add(abs(d-e)*.15f);add((d-e)*.15f);add(d+1<=e);add(e<=1);
            add((side?e-d:d-e)>1&&obj==5);add((side?e-d:d-e)>1&&obj==3);
        }
        for(int b=0;b<2;b++){
            x[n++]=(b==0?g==3:g==5);x[n++]=min(1.6f,served[b]*16.f/(t+20));x[n++]=lastFrom[b]>=0;
            x[n++]=min(1.5f,(t-(b?plateTime:foodTime))*.025f);
            x[n++]=delay[b]/(24.f*(edge[b]+1));
            x[n++]=min(1.6f,edge[b]*24.f/(t+28));
            x[n++]=min(1.5f,(t+3.f)/(36.f*(edge[b]+1)));x[n++]=min(2.f,t*.008f)*(edge[b]==0);
        }
        assert(n==NX29);return n;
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
#define Fn Net29
#define NIN NX29
#define resume25 replay29
#include "resume25.h"
