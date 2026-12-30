// Paired rollouts on training teammates. No teammate parameters are used in the decision features.
#include "schedule29.hpp"
#undef NA
#undef Fn
#undef NIN
#undef forkmemory
#undef resume25
#undef equivalent
constexpr int YC=NX29+96;
using Correction=Policy25<YC,96,48,24>;
static Net29 policy;
static int shake;
PUBLIC void confirm29(const Net29*model,int perturb){policy=*model;shake=perturb;}
template<int N,int J,int K> inline void getScores(const Policy25<N,J,K,24>&fn,const float*x,float*v){
    float u[J],w[K];
    memcpy(u,fn.a,sizeof u);memcpy(w,fn.b,sizeof w);memcpy(v,fn.c,24*sizeof(float));
    for(int j=0;j<N;j++)if(x[j])for(int k=0;k<J;k++)u[k]+=x[j]*fn.A[j][k];
    for(int j=0;j<J;j++){float a=tanhf(u[j]);for(int k=0;k<K;k++)w[k]+=a*fn.B[j][k];}
    for(int j=0;j<K;j++){float a=tanhf(w[j]);for(int k=0;k<24;k++)v[k]+=a*fn.C[j][k];}
}
struct Compare29:Profile29{
    int opt=-1,begin=-1;
    void log(const World&x,const World&z,int i,int a,int t){
        note(x,z,i,a,t);
        if(opt>=0&&interrupt(x,z,i,a,t-begin,opt))opt=-1;
    }
    int ranked(const World&z,int i,int t,float*x,float*h,float*y){
        features(z,i,t,x,h);
        getScores(policy,x,y);
        for(int u=0;u<24;u++)y[u]+=h[u];
        int best=max_element(y,y+24)-y;
        if(shake&&((tail>=3&&tail%4==3)||(empty>=28&&empty%5==3)||(memo.blocked>=7&&t%5==0))){
            float v=y[best];y[best]-=100.f;
            int alt=max_element(y,y+24)-y;
            if(h[alt]>-40)best=alt;
            else y[best]=v;
        }
        for(int a=0;a<24;a++){
            x[NX29+a]=a==best?1.8f:0.f;
            x[NX29+24+a]=h[a]>-40?1.f:0.f;
            x[NX29+48+a]=h[a]>-40?.14f*clamp(h[a],-8.f,8.f):0.f;
            x[NX29+72+a]=h[a]>-40?max(-1.5f,(y[a]-y[best])*.1f):0.f;
        }
        return best;
    }
    int nominate(int best,float*x,float*h,float*y,const Correction&net,float minimum,float slope,float*out=nullptr){
        float vals[24];getScores(net,x,vals);
        if(out)memcpy(out,vals,sizeof vals);
        float high=minimum;
        int result=best;
        for(int u=0;u<24;u++){
            if(u==best||h[u]<-40)continue;
            float value=vals[u]-slope*min(15.f,y[best]-y[u]);
            if(value>high)high=value,result=u;
        }
        return result;
    }
    int next(const World&z,int i,int t,const Correction*net=nullptr,float cutoff=0,float slope=0,int*stats=nullptr){
        int a=opt<0?-1:action(z,i,t,opt,t-begin);
        if(a>=0)return a;
        float x[YC],h[24],y[24];
        int best=ranked(z,i,t,x,h,y);
        begin=t;opt=net?nominate(best,x,h,y,*net,cutoff,slope):best;
        if(stats){stats[0]++;stats[1]+=opt!=best;}
        a=action(z,i,t,opt,0);
        return a<0?4:a;
    }
};
struct Roll29{
    int orders=0,fed=0,taken=0,jams=0,moved=0,stuck=0;
    float credit=0.f;
    void track(World&z,int i,int t,int a,int q,float temp,float uniform,Compare29&self,float weight){
        int j=1-i;
        B acts[2],raw[2][NF];acts[i]=a;acts[j]=peers[q].sample(z,t,temp,j,uniform);
        move24(acts,raw[0]);self.log(z,all[0],i,a,t+1);
        int d=raw[0][5]+raw[1][5],f=raw[0][2]+raw[1][2],k=raw[0][4]+raw[1][4];
        orders+=d;fed+=f;taken+=k;jams+=raw[i][8]+raw[j][8];
        moved+=z.pose[i]/4!=all[0].pose[i]/4;
        stuck+=self.empty>=33;
        credit+=weight*(.154f*f+.146f*k+.392f*d);
    }
    float score(bool final)const{
        if(final)return .88f*orders+.12f*credit-.0008f*jams;
        return .82f*credit+.18f*orders-.0018f*jams-.0014f*stuck;
    }
};
static int alternative(Compare29&actor,const World&z,int i,int t,int best,float*h,float*y){
    int a=actor.action(z,i,t,best,0);
    float mass=0,weights[24]={};
    float width=rand25()<.44f?.25f:.094f;
    for(int u=0;u<24;u++){
        if(h[u]<-40||u==best)continue;
        int v=actor.action(z,i,t,u,0);
        if(v<0||v==a&&(u>=12||best>=12||u==best))continue;
        float delta=min(17.f,y[best]-y[u]);
        float score=expf(-width*delta);
        if(u>=12&&u<18)score*=.21f;
        if(v==a)score*=.23f;
        if(u>=18)score*=1.24f;
        mass+=weights[u]=score;
    }
    if(!(mass>0))return -1;
    float pick=rand25()*mass;
    for(int u=0;u<24;u++)if((pick-=weights[u])<0)return u;
    return -1;
}
constexpr int RC29=14;
PUBLIC int branches29(int seed,int rows,int forks,int horizon,const int*init,const int*actors,const float*temps,
                       float*features,float*data,int*result,const Correction*newer,float margin,float slope){
    n=1;rg.seed(seed);int used=0;
    for(int b=0;b<rows;b++){
        int i=b%2,q=actors[b],start=used;
        reset24(init+2*b);
        Compare29 self;self.initialize(all[0],i);
        Roll29 main;
        float unif[400];for(float&u:unif)u=rand25();
        int stride=max(4,361/forks);
        int when=16+rg()%stride,changed=0;
        int cnt[2]={};
        for(int t=0;t<400;t++){
            World z=all[0];
            int a=self.opt<0?-1:self.action(z,i,t,self.opt,t-self.begin);
            if(a<0){
                float x[YC],h[24],y[24];
                int best=self.ranked(z,i,t,x,h,y);
                self.begin=t;
                self.opt=newer?self.nominate(best,x,h,y,*newer,margin,slope):best;
                cnt[0]++;cnt[1]+=self.opt!=best;
                if(t>=when&&t<390&&used-start<forks){
                    int alt=alternative(self,z,i,t,best,h,y);
                    if(alt>=0){
                        int stop=min(400,t+horizon*3/4+int(rg()%(horizon/2+1)));
                        Roll29 ref[2];
                        for(int k=0;k<2;k++){
                            all[0]=z;Compare29 player=self;
                            player.opt=k?alt:best;
                            for(int l=t;l<stop;l++){
                                World before=all[0];
                                int act=player.next(before,i,l);
                                ref[k].track(before,i,l,act,q,temps[b],unif[l],player,1.f-.72f*(l-t)/(stop-t));
                            }
                        }
                        all[0]=z;
                        float*r=data+RC29*used;
                        r[0]=b;r[1]=t;r[2]=best;r[3]=alt;r[4]=stop-t;
                        r[5]=ref[1].score(stop==400)-ref[0].score(stop==400);
                        r[6]=ref[0].orders;r[7]=ref[1].orders;
                        r[8]=ref[0].fed;r[9]=ref[1].fed;
                        r[10]=ref[0].taken;r[11]=ref[1].taken;
                        r[12]=y[best]-y[alt];r[13]=self.opt;
                        memcpy(features+YC*used,x,sizeof x);used++;
                        when=16+(used-start)*stride+rg()%stride;
                    }
                }
                a=self.action(z,i,t,self.opt,0);
            }
            main.track(z,i,t,a<0?4:a,q,temps[b],unif[t],self,1.f);
        }
        result[3*b]=main.orders;result[3*b+1]=cnt[0];result[3*b+2]=cnt[1];
    }
    return used;
}

PUBLIC int trialReplay(int nrow,const int16_t*info,const float*uniforms,const int16_t*trace,const Correction*net,
                           int16_t*res,int16_t*out,float cutoff,float slope){
    int total=0;n=1;
    for(int b=0;b<nrow;b++){
        int i=info[3*b],j=i^1,q=info[3*b+1],start=info[3*b+2];
        auto log=trace+24*400*b;
        int v[2];v[i]=log[0];v[j]=log[1];reset24(v);
        Compare29 actor;actor.initialize(all[0],i);
        int delivered=0,miss=0,jams=0,stalls=0,stats[2]={};
        for(int t=0;t<400;t++){
            auto z=all[0];auto row=log+24*t;
            if(t<=start&&!same29(z,row,i))return -(1+t);
            int u=t<start?row[6]:actor.next(z,i,t,net,cutoff,slope,stats);
            int r=peers[q].sample(z,t,1.f,j,uniforms[b*400+t]);
            if(t<start){miss+=row[7]!=r;r=row[7];}
            B acts[2],raw[2][NF];acts[i]=u;acts[j]=r;
            move24(acts,raw[0]);actor.log(z,all[0],i,u,t+1);
            delivered+=raw[0][5]+raw[1][5];jams+=raw[i][8]+raw[j][8];stalls+=actor.empty>32;
            if(out){auto dst=out+(400*b+t)*4;dst[0]=u;dst[1]=r;dst[2]=delivered;dst[3]=actor.opt;}
        }
        auto f=res+6*b;f[0]=delivered;f[1]=stats[0];f[2]=miss;f[3]=jams;f[4]=stats[1];f[5]=stalls;
        total+=miss;
    }
    return total;
}
static Compare29 tempVerify;
PUBLIC int policyCheck(const int*buf,int i,int t,int last,const Correction*net,float*x,float*h,float*value,int*flag,float cutoff,float slope){
    World z{};z.pose[0]=buf[0];z.pose[1]=buf[1];z.hand[0]=buf[2];z.hand[1]=buf[3];z.stage[0]=buf[4];z.stage[1]=buf[5];
    for(int c=0;c<length;c++)z.stock[c]=B(buf[6+c]);
    if(last<0){tempVerify=Compare29{};tempVerify.initialize(z,i);}
    else tempVerify.log(all[0],z,i,last,t);
    all[0]=z;
    int a=tempVerify.opt<0?-1:tempVerify.action(z,i,t,tempVerify.opt,t-tempVerify.begin);
    flag[0]=-1;flag[1]=tempVerify.opt;
    if(a>=0)return a;
    float y[24];
    int best=tempVerify.ranked(z,i,t,x,h,y);
    int opt=tempVerify.nominate(best,x,h,y,*net,cutoff,slope,value);
    flag[0]=best;flag[1]=opt;
    tempVerify.begin=t;tempVerify.opt=opt;
    a=tempVerify.action(z,i,t,opt,0);
    return a<0?4:a;
}

