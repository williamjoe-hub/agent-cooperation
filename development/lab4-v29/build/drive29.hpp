// Learn the residual choice of movement between task selections.
// All inputs are computed from visible geometry and within-episode actions.
#include "eager29.hpp"
#undef NA
#undef Fn
#undef NIN
#undef forkmemory
#undef resume25
#undef equivalent
constexpr int ND=352,NR=18;
using Driver=Policy25<ND,64,48,5>;
static Net29 meal;
static int shake29=0,driveMode=0;
PUBLIC void vehicles(const Net29 *fn,int shake,int mode){meal=*fn;shake29=shake;driveMode=mode;}
inline int norm29(int a,int b){return abs(a%width-b%width)+abs(a/width-b/width);}
struct Street: Profile29 {
    int opt=-1,begin=0;
    int macro(const World&z,int i,int t){
        int a=opt<0?-1:action(z,i,t,opt,t-begin);
        if(a>=0)return a;
        float x[NX29],h[24];
        features(z,i,t,x,h);
        opt=meal.choose(x,h,0.f,true);
        if(shake29&&((tail>=3&&tail%4==3)||(empty>=28&&empty%5==3)||(memo.blocked>=7&&t%5==0))){
            h[opt]-=100;int b=meal.choose(x,h,0.f,true);if(h[b]>-40)opt=b;
        }
        begin=t;a=action(z,i,t,opt,0);
        return a<0?4:a;
    }
    void log(const World&z,const World&y,int i,int a,int t){
        note(z,y,i,a,t);
        if(opt>=0&&interrupt(z,y,i,a,t-begin,opt))opt=-1;
    }
    int encodeRoad(const World&z,int i,int t,int a,float*x,float*h){
        if(opt<0||opt>=12||a>=4)return 0;
        int c=target[opt],s=z.pose[i],p=s/4,q=z.pose[1-i],y=q/4;
        if(c<0||adj[s][a]/4==p)return 0;
        int d=paths(s)[c].d,m=norm29(p,y),j=1-i;
        if(d<=2&&m>2)return 0;
        if(m>4&&!(driveMode&1))return 0;
        int front=adj[q][q%4]/4,good=0;
        bool pressing=(m<=2||memo.jam>0||y==adj[s][a]/4);
        bool rush=t>=380||z.hand[i]==9;
        for(int u=0;u<5;u++){
            int v=adj[s][u],l=v/4;
            int extra=paths(v)[c].d+1-d;
            h[u]=-80.f;
            if(u==a)h[u]=.65f;
            else if(u==4){
                if(pressing&&tail<2)h[u]=-.68f-.36f*(rush||tail>0);
            }else if(l!=p){
                if(l==y)continue;
                if(extra<=0)h[u]=0;
                else if(pressing&&extra<=2)h[u]=-.53f*extra-.51f*rush;
                else if(m<=3&&extra==1)h[u]=-.83f;
            }
            good+=h[u]>-40.f;
        }
        if(good<=1)return 0;
        int r=0;
        auto set=[&](float z){x[r++]=z;};
        auto scale=[&](int v){set(.125f*clamp(v,-12,12));};
        auto valid=[&](int v,int n){for(int a=0;a<n;a++)set(a==v);};
        for(int b=0;b<2;b++){
            int location=z.pose[i^b],w=location/4;
            valid(w%width-1,7);valid(w/width-1,7);valid(location%4,4);valid(kind27(z.hand[i^b]),4);
            set(edgecount(w)*.25f);scale(memo.still[b]);scale(memo.hold[b]);set(memo.still[b]>=3);
        } // 52
        for(int b=0;b<2;b++){
            int v=z.stage[b];set(v==0);set(v<=20);set(v==21);set(v==22);set(v==23);set(min(v,20)*.05f);
            set(v<=6);set(v<=13);scale(paths(s)[design[b]].d);scale(paths(q)[design[b]].d);
        } // 72
        valid(opt,12);valid(a,4);valid(last,6); // 94
        for(int b=0;b<5;b++)valid(hist[b]-1,10);
        for(int b=0;b<2;b++)valid(picked[b]-1,7); // 158
        scale(m);scale(d);scale(paths(s,y)[c].d-d);
        scale(paths(q)[c].d);scale(front%width-p%width);scale(front/width-p/width);
        set(rush);set(pressing);set(memo.jam/6.f);scale(empty);scale(tail);scale(memo.blocked);
        set(t*.0025f);set(t>=350);set(d<3);set(m<3); // 174
        int dest[5]={food[0],dish[0],pass[0],design[0],design[1]};
        for(int u=0;u<5;u++){
            int v=adj[s][u],l=v/4;
            set(h[u]>-40.f);set(u==a);set(h[u]>-40.f?h[u]:0.f);set(l==y);set(l==p);
            set(l==front);set(l==before[0]);set(l==before[1]);set(edgecount(l)*.25f);
            set(norm29(y,l)*.125f);set(norm29(front,l)*.125f);
            scale(paths(v)[c].d);scale(paths(v)[c].d+1-d);scale(paths(v,y)[c].d-d);
            for(int b=0;b<4;b++){
                int f=adj[q][b]/4;
                set(f==l);set(f==p&&l==y);set(f!=y&&f!=l&&norm29(l,f)<=1);
            }
            for(int b:dest){
                auto rt=paths(q)[b];
                set(adj[q][rt.first]/4==l&&rt.first<4);
            }
            scale(l%width-c%width);scale(l/width-c/width);
        } // 339
        assert(r<=ND);fill(x+r,x+ND,0.f);
        return r;
    }
};
PUBLIC int steer(int seed,int batch,int evaluation,const int*init,const int*actors,const float*temps,
                  const Driver*net,const Driver*anchor,float*obs,float*bias,float*record,int*counts,int frozen){
    n=1;rg.seed(seed);int used=0;
    float streams[2][400];int change[2];
    for(int b=0;b<batch;b++){
        int i=b%2,j=1-i,q=actors[b],start=used;
        if(b%4<2||evaluation){
            for(float&u:streams[i])u=rand25();
            change[i]=evaluation?21:(rg()%5==0?int(56+rg()%184):int(13+rg()%29));
        }
        reset24(init+2*b);
        Street self;self.initialize(all[0],i);
        const bool fixed=frozen&&b%4<2;
        float* r=nullptr;
        for(int t=0;t<400;t++){
            World z=all[0];int a=self.macro(z,i,t);
            float *x=obs+used*ND,*h=bias+used*5;
            bool tryChoice=!fixed&&t>=change[i]&&self.encodeRoad(z,i,t,a,x,h);
            if(tryChoice||!t){
                if(!tryChoice){fill(x,x+ND,0.f);fill(h,h+5,0.f);}
                r=record+used*NR;fill(r,r+NR,0.f);used++;
                int sel=tryChoice?net->choose(x,h,rand25(),evaluation):0;
                r[0]=sel;r[1]=t;r[2]=b;r[3]=tryChoice;
                if(tryChoice){
                    r[15]+=sel!=a;
                    r[16]+=max(0,1+paths(adj[z.pose[i]][sel])[self.target[self.opt]].d-paths(z.pose[i])[self.target[self.opt]].d);
                    a=sel;
                }
            }
            r[4]++;
            B acts[2],raw[2][NF];acts[i]=a;acts[j]=peers[q].sample(z,t,temps[b],j,streams[i][t]);
            move24(acts,raw[0]);self.log(z,all[0],i,a,t+1);
            for(int k=0;k<2;k++){
                auto v=raw[i^k];
                r[5+4*k]+=v[2];r[6+4*k]+=v[3];r[7+4*k]+=v[4];r[8+4*k]+=v[5];
            }
            r[13]+=raw[i][8];r[14]+=raw[j][8];
            r[17]+=self.empty>32;
        }
        counts[b]=used-start;
    }
    return used;
}
PUBLIC int driveReplay(int nrow,const int16_t*info,const float*uniforms,const int16_t*trace,const Driver*net,
                           int16_t*res,int16_t*out,int level){
    int total=0;n=1;
    for(int b=0;b<nrow;b++){
        int i=info[3*b],j=i^1,q=info[3*b+1],start=info[3*b+2];
        auto log=trace+24*400*b;
        int v[2];v[i]=log[0];v[j]=log[1];reset24(v);
        Street actor;actor.initialize(all[0],i);
        int delivered=0,events=0,miss=0,altered=0,jams=0,stalls=0;
        for(int t=0;t<400;t++){
            auto z=all[0];auto row=log+24*t;
            if(t<=start&&!same29(z,row,i))return -(1+t);
            int u=row[6];
            if(t>=start){
                u=actor.macro(z,i,t);float x[ND],h[5];
                if(level>=0&&actor.encodeRoad(z,i,t,u,x,h)){
                    events++;h[u]+=.25f*level;
                    int guess=net->choose(x,h,0,true);altered+=guess!=u;u=guess;
                }
            }
            int r=peers[q].sample(z,t,1.f,j,uniforms[b*400+t]);
            if(t<start){miss+=row[7]!=r;r=row[7];}
            B acts[2],raw[2][NF];acts[i]=u;acts[j]=r;
            move24(acts,raw[0]);actor.log(z,all[0],i,u,t+1);
            delivered+=raw[0][5]+raw[1][5];jams+=raw[i][8]+raw[j][8];stalls+=actor.empty>32;
            if(out){auto dst=out+(400*b+t)*4;dst[0]=u;dst[1]=r;dst[2]=delivered;dst[3]=actor.opt;}
        }
        auto f=res+6*b;f[0]=delivered;f[1]=events;f[2]=miss;f[3]=jams;f[4]=altered;f[5]=stalls;
        total+=miss;
    }
    return total;
}
static Street driverTest;
PUBLIC int driveCheck(const int*buf,int i,int t,int last,const Driver*net,float*x,float*h,int*flag){
    World z{};z.pose[0]=buf[0];z.pose[1]=buf[1];z.hand[0]=buf[2];z.hand[1]=buf[3];z.stage[0]=buf[4];z.stage[1]=buf[5];
    for(int c=0;c<length;c++)z.stock[c]=B(buf[6+c]);
    if(last<0){driverTest=Street{};driverTest.initialize(z,i);}
    else driverTest.log(all[0],z,i,last,t);
    all[0]=z;
    int a=driverTest.macro(z,i,t);
    int r=driverTest.encodeRoad(z,i,t,a,x,h);
    flag[0]=r;flag[1]=a;flag[2]=driverTest.opt;
    return r?net->choose(x,h,0,true):a;
}

