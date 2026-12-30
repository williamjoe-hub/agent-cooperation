// A short learned opening followed by the incumbent actor. Each paired episode
// starts at an observation history played by the real release and a training peer.
#include "schedule29.hpp"
#undef NA
#undef Fn
#undef NIN
#undef forkmemory
#undef resume25
#undef equivalent
struct Early29: Profile29{
    int opt=-1,begin=0;
    void log(const World&z,const World&y,int i,int a,int t){
        note(z,y,i,a,t);
        if(opt>=0&&interrupt(z,y,i,a,t-begin,opt))opt=-1;
    }
    int select(int t,const float*x,float*h,const Net29&net,bool greedy,int shake){
        int k=net.choose(x,h,rand25(),greedy);
        if(greedy&&shake&&((tail>=3&&tail%4==3)||(empty>=28&&empty%5==3)||(memo.blocked>=7&&t%5==0))){
            float old=h[k];h[k]-=100;int b=net.choose(x,h,0,true);h[k]=old;
            if(b!=k&&h[b]>-40)k=b;
        }
        return k;
    }
    int next(const World&z,int i,int t,const Net29&net,int shake){
        int a=opt<0?-1:action(z,i,t,opt,t-begin);
        if(a>=0)return a;
        float x[NX29],h[24];features(z,i,t,x,h);
        opt=select(t,x,h,net,true,shake);
        begin=t;a=action(z,i,t,opt,0);
        return a<0?4:a;
    }
};
PUBLIC int tutorial29(int seed,int rows,int eval,int prefixlen,const int16_t*trace,const int*actors,const float*temps,const int*epochs,
                      const Net29*net,const Net29*anchor,float*obs,float*bias,float*record,int*counts,int shake){
    n=1;rg.seed(seed);int used=0;
    float streams[2][400];
    for(int b=0;b<rows;b++){
        int i=b%2,j=1-i,q=actors[b],start=used;
        int t=epochs[3*b],change=epochs[3*b+1],limit=epochs[3*b+2];
        if(b%4<2||eval)for(float&u:streams[i])u=rand25();
        auto lines=trace+b*prefixlen*9;
        int pos[2]={lines[0],lines[1]};
        reset24(pos);Early29 actor;actor.initialize(all[0],i);
        for(int r=0;r<t;r++){
            World z=all[0];
            auto line=lines+9*r;
            if(z.pose[0]!=line[0]||z.pose[1]!=line[1])return -301-r;
            B acts[2],raw[2][NF];acts[i]=line[2];acts[j]=line[3];
            move24(acts,raw[0]);actor.log(z,all[0],i,acts[i],r+1);
        }
        bool fixed=!eval&&b%4<2;
        while(t<limit){
            float*x=obs+NX29*used,*h=bias+24*used,*r=record+18*used;
            actor.features(all[0],i,t,x,h);
            bool learn=!fixed&&t<change;
            int a=actor.select(t,x,h,learn?*net:*anchor,eval||!learn,shake);
            actor.opt=a;actor.begin=t;
            fill(r,r+18,0.f);r[0]=a;r[1]=t;r[2]=b;r[3]=learn;
            do{
                World z=all[0];int u=actor.action(z,i,t,a,t-actor.begin);
                if(u<0){if(t>actor.begin)break;u=4;}
                B acts[2],raw[2][NF];
                acts[i]=u;acts[j]=peers[q].sample(z,t,temps[b],j,streams[i][t]);
                move24(acts,raw[0]);t++;
                actor.log(z,all[0],i,u,t);
                for(int k=0;k<2;k++){
                    auto v=raw[i^k];
                    r[5+4*k]+=v[2];r[6+4*k]+=v[3];r[7+4*k]+=v[4];r[8+4*k]+=v[5];
                }
                r[13]+=raw[i][7];r[14]+=raw[i][8];
                r[15]+=actor.empty>=30;r[16]+=actor.tail>=5;r[17]+=raw[j][8];
            }while(actor.opt>=0&&t<limit&&t!=change);
            r[4]=t-actor.begin;used++;
        }
        counts[b]=used-start;
    }
    return used;
}
PUBLIC int startReplay(int nrow,const int16_t*info,const float*uniforms,const int16_t*trace,const Net29*policy,const Net29*incumbent,
                      int16_t*res,int16_t*out,int shake){
    int total=0;n=1;rg.seed(12031);
    for(int b=0;b<nrow;b++){
        int i=info[4*b],j=i^1,q=info[4*b+1],start=info[4*b+2],change=info[4*b+3];
        auto log=trace+24*400*b;
        int v[2];v[i]=log[0];v[j]=log[1];reset24(v);
        Early29 a;a.initialize(all[0],i);
        int delivered=0,miss=0,jams=0,first=400,second=400,early=0;
        for(int t=0;t<400;t++){
            auto z=all[0];auto row=log+24*t;
            if(t<=start&&!same29(z,row,i))return -(1+t);
            if(t==change)a.opt=-1;
            int u=t<start?row[6]:a.next(z,i,t,t<change?*policy:*incumbent,shake);
            int r=peers[q].sample(z,t,1.f,j,uniforms[b*400+t]);
            if(t<start){miss+=row[7]!=r;r=row[7];}
            B acts[2],raw[2][NF];acts[i]=u;acts[j]=r;
            move24(acts,raw[0]);a.log(z,all[0],i,u,t+1);
            delivered+=raw[0][5]+raw[1][5];jams+=raw[i][8]+raw[j][8];
            if(delivered)first=min(first,t+1);if(delivered>=2)second=min(second,t+1);
            if(t==139)early=delivered;
            if(out){auto dst=out+(400*b+t)*4;dst[0]=u;dst[1]=r;dst[2]=delivered;dst[3]=a.opt;}
        }
        auto f=res+6*b;f[0]=delivered;f[1]=first;f[2]=miss;f[3]=jams;f[4]=second;f[5]=early;
        total+=miss;
    }
    return total;
}

