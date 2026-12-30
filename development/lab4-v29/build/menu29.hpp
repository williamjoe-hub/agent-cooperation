// One scoring rule for all goals and both pots. Each candidate is represented
// by predicted postconditions and travel costs, independent of station order.
#include "council29.hpp"
#undef forkmemory
#undef NIN
#undef Fn
constexpr int NK=22,NF29=144,H29=48,J29=24;
struct Shared29{
    float A[NX29][H29],a[H29],B[NF29][H29],b[H29],C[H29][J29],c[J29],D[J29],d;
    int choose(const float*x,const float*h,const float*opts,float draw,bool greedy,float scale,float*dst=nullptr)const{
        float g[H29],scores[NK];
        memcpy(g,a,sizeof g);
        for(int j=0;j<NX29;j++)if(x[j])for(int k=0;k<H29;k++)g[k]+=x[j]*A[j][k];
        for(int k=0;k<H29;k++)g[k]=tanhf(g[k])+b[k];
        for(int j=0;j<NK;j++){
            scores[j]=h[j];if(h[j]<=-40)continue;
            float u[H29],v[J29];memcpy(u,g,sizeof u);memcpy(v,c,sizeof v);
            auto f=opts+NF29*j;
            for(int r=0;r<NF29;r++)if(f[r])for(int k=0;k<H29;k++)u[k]+=f[r]*B[r][k];
            for(int k=0;k<H29;k++){float z=tanhf(u[k]);for(int r=0;r<J29;r++)v[r]+=z*C[k][r];}
            float p=d;for(int r=0;r<J29;r++)p+=tanhf(v[r])*D[r];
            scores[j]+=p*scale;
        }
        if(dst)memcpy(dst,scores,sizeof scores);
        int best=max_element(scores,scores+NK)-scores;
        if(greedy)return best;
        float mass=0,hi=scores[best];
        for(float&w:scores){mass+=expf(w-hi);w=mass;}
        for(int k=0;k<NK;k++)if(draw*mass<scores[k])return k;
        return best;
    }
};
struct Choice29:Profile29{
    int add[4];
    int action(const World&z,int i,int t,int u,int span){
        if(u<18)return Profile29::action(z,i,t,u,span);
        int c=add[u-18];
        if(c<0)return -1;
        int a=step25(z.pose[i],z.pose[1-i],c,memo.blocked,memo.jam,memo.still[1]);
        return a==5&&u<20?4:a;
    }
    void offer(const World&z,int i,int t,float*x,float*h,float*options,const Net29*teacher,int nv){
        Profile29::features(z,i,t,x,h);
        float avg[18]={};
        for(int i=0;i<nv;i++){
            auto&p=teacher[i];
            float a[80],v[48];
            memcpy(a,p.a,sizeof a);memcpy(v,p.b,sizeof v);
            for(int j=0;j<NX29;j++)if(x[j])for(int k=0;k<80;k++)a[k]+=x[j]*p.A[j][k];
            for(int j=0;j<80;j++){float w=tanhf(a[j]);for(int k=0;k<48;k++)v[k]+=w*p.B[j][k];}
            for(int j=0;j<48;j++){float w=tanhf(v[j]);for(int k=0;k<18;k++)avg[k]+=w*p.C[j][k];}
            for(int j=0;j<18;j++)avg[j]+=p.c[j];
        }
        float top=-100.f;
        for(int j=0;j<18;j++){if(h[j]<=-40)h[j]=-80.f;else top=max(top,h[j]+=avg[j]/nv);}
        for(int j=0;j<18;j++)if(h[j]>-40)h[j]=max(-14.f,h[j]-top);
        int s=z.pose[i],q=z.pose[1-i],w=z.hand[i],mate=z.hand[1-i],o=food[0],b=dish[0],g=pass[0];
        auto mine=paths(s),other=paths(q),block=paths(s,q/4);
        fill(add,add+4,-1);fill(h+18,h+NK,-80.f);
        int count=0,need=0;
        for(int c=0;c<length;c++)count+=z.stock[c]==3;
        for(int j=0;j<2;j++)need+=max(0,z.stage[j]-20);
        for(int j=0;j<2;j++){
            int p=design[j],timer=z.stage[j],dt=mine[p].d,dq=other[p].d;
            bool filling=w==3&&timer<=20&&mate==5;
            bool ready=w==5&&timer==21&&mate==3;
            int gap=(filling?max(timer+1,dq):dq)-dt;
            if((filling||ready)&&gap<=9){
                add[j]=p;
                h[18+j]=-1.4f-.28f*max(gap,0)-.057f*dt;
            }
            if(w!=3||timer<=21||count+1>=need||t>356)continue;
            int value=1,slot=-1;
            auto from=paths(mine[p].end);
            for(int c=0;c<length;c++)if(board[c]==2&&!z.stock[c]&&mine[c].d<7&&from[c].d<21){
                if(mine[c].end/4==from[c].end/4)continue;
                int cost=mine[c].d+paths(mine[c].end)[o].d+from[c].d+paths(from[c].end)[p].d;
                int saving=dt+from[o].d-cost;
                // Only cases where the serving shortcut saves a return trip.
                if(saving>value){value=saving;slot=c;}
            }
            if(slot>=0){
                int same=-1;
                for(int k=6;k<=10;k++)if(target[k]==slot&&h[k]>-40)same=k;
                if(j&&add[2]==slot)same=20;
                float bonus=-3.f+.18f*min(12,value);
                if(same>=0)h[same]=max(h[same],bonus);
                else{add[2+j]=slot;h[20+j]=bonus;}
            }
        }
        int minP=min(z.stage[0],z.stage[1]),left=400-t;
        for(int a=0;a<NK;a++){
            if(h[a]<-40)continue;
            float*u=options+a*NF29;
            int n=0;
            auto write=[&](float v){u[n++]=v;};
            auto gap=[&](int v){write(.11f*clamp(v,-12,12));};
            auto dist=[&](int v){write(.058f*min(25,v));};
            auto total=[&](int v){write(.016f*min(90,v));};
            auto one=[&](int v,int m){for(int k=0;k<m;k++)write(k==v);};
            int c=a<12&&a!=1?target[a]:a>=18?add[a-18]:-1;
            bool shelf=c>=0&&board[c]==2;
            int kind=a==0?0:a==2?1:a==5?2:shelf?(w==1?3:4):c>=0?(w==3?5:6):a==1?7:a==13?8:9;
            int first=action(z,i,t,a,0);if(first<0)first=4;
            int pos=c>=0?mine[c].end:adj[s][first];
            int dt=c>=0?mine[c].d:1;
            int dq=c>=0?other[c].d:0;
            int step=adj[s][first]/4;
            int after=w;
            if(c>=0){
                if(shelf)after=w==1?z.stock[c]:1;
                else after=a==0?3:a==2?5:w==5?9:1;
            }
            one(kind,10);one(kind27(w),4);one(kind27(mate),4);one(kind27(after),4);
            write(a>=18);write(a>=20);write(a==11);write(a==10);
            write(max(-2.f,h[a]*.22f));write(h[a]>-.20f);write(h[a]>-1.2f);
            write(first==5);write(first==4);write(step==s/4);write(step==q/4);
            write(step==adj[q][q%4]/4);write(step==before[0]);write(step==before[1]);
            write(edgecount(step)*.25f);write(edgecount(pos/4)*.25f);
            dist(dt);dist(dq);gap(dt-dq);gap(c>=0?block[c].d-dt:0);
            write(c>=0&&block[c].d>45);write(dt<=2);write(dt<=4);
            int elapsed=left-dt;
            total(elapsed);write(need/6.f);write(count*.25f);write(minP<=20);write(minP<=6);
            auto post=paths(pos);
            for(int y:{o,b,g}){
                dist(post[y].d);gap(mine[y].d-post[y].d);gap(dt+post[y].d-other[y].d);
            }
            int m0=design[0],m1=design[1];
            int firstPot=(c==m1||(c!=m0&&post[m1].d<post[m0].d));
            for(int jj=0;jj<2;jj++){
                int j=firstPot^jj,p=design[j],tv=z.stage[j],remain=max(tv-20,0);
                auto from=paths(post[p].end);
                int timed=max(0,tv-dt);
                int f=post[o].d+paths(post[o].end)[p].d;
                int b0=post[b].d+paths(post[b].end)[p].d;
                int mf=other[o].d+paths(other[o].end)[p].d;
                int mb=other[b].d+paths(other[b].end)[p].d;
                int loop=from[o].d+paths(from[o].end)[p].d;
                int service=from[b].d+paths(from[b].end)[p].d;
                int goal=from[g].d;
                int food=after==3?post[p].d:f+(after==1?0:after==9?post[g].d:3);
                int dish=after==5?post[p].d:b0+(after==1?0:3);
                int feed=mate==3?other[p].d:mf+(mate==1?0:mate==9?other[g].d:3);
                int plate=mate==5?other[p].d:mb+(mate==1?0:3);
                write(c==p);write(tv<=20);write(tv==21);write(tv==22);write(tv==23);write(tv<=6);
                write(.05f*min(tv,20));gap(timed);gap(tv-other[p].d);
                dist(post[p].d);dist(other[p].d);gap(dt+post[p].d-mine[p].d);
                gap(dt+post[p].d-other[p].d);gap(dt+post[p].d-tv);
                dist(f);dist(b0);dist(loop);dist(service);dist(goal);
                gap(dt+food-feed);gap(dt+dish-plate);
                write(other[p].d<=4);write(other[p].d<=8);
                int lag=dt,next=tv,bonus=0;
                if(c==p){
                    if(tv<=20&&w==5){lag=max(dt,tv+1);next=23;bonus=1;}
                    if(tv>20&&w==3)next=tv==21?20:tv-1;
                    if(tv<=20&&w==3){lag=max(dt,max(tv+1,int(other[p].d))+1);next=22;}
                    if(tv==21&&w==5){lag=max(dt,int(other[p].d)+20);next=23;bonus=1;}
                }
                int need2=max(0,next-20),due=next<=20?(tv>20?lag+20:tv+1):0;
                int solo=need2?lag+food+(need2-1)*loop+max(20,service)+goal:max(lag+dish,due)+goal;
                int pair=999,own=999,supply=999;
                for(int k=0;k<=need2;k++){
                    int aa=k?lag+food+(k-1)*loop:0;
                    int bb=need2-k?feed+(need2-k-1)*loop:0;
                    int hot=need2?max(aa,bb)+20:due;
                    int home=max(hot,k?aa+service:lag+dish)+goal;
                    int away=max(hot,need2-k?bb+service:plate)+goal;
                    pair=min(pair,min(home,away));own=min(own,home);
                    if(k)supply=min(supply,away);
                }
                total(solo);total(pair);gap(left-solo);gap(left-pair);gap(own-pair);gap(supply-pair);
                write(left>=pair);write(left>=solo);write(left>=pair+8);write(left>=solo+8);
                write(bonus);write(mate==5&&tv<=20&&other[p].d+1<=tv);
                write(mate==3&&tv==21&&other[p].d<=dt+2);
                if(shelf){
                    int front=paths(from[c].end)[p].d+from[c].d;
                    gap(loop-front);gap(mine[p].d+from[o].d-(dt+post[o].d+front));
                    gap(feed-(other[c].d+paths(other[c].end)[p].d));
                    write(from[c].end/4!=pos/4);
                }else{for(int l=0;l<4;l++)write(0);}
            }
            assert(n<=NF29);fill(u+n,u+NF29,0.f);
        }
    }
};


PUBLIC int trainShared29(int seed,int rows,int evaluation,const int*init,const int*actors,const float*temps,
                  const Shared29*net,const Net29*anchor,float*obs,float*bias,float*options,float*record,int*counts,int frozen){
    n=1;rg.seed(seed);int used=0;
    float streams[2][400];int change[2];
    for(int b=0;b<rows;b++){
        int i=b%2,j=1-i,q=actors[b],start=used;
        if(b%4<2||evaluation){
            for(float&u:streams[i])u=rand25();
            change[i]=evaluation?0:(rg()%10<7?16+rg()%42:0);
        }
        reset24(init+2*b);
        Choice29 self;self.initialize(all[0],i);int t=0;
        const bool fixed=frozen&&b%4<2;
        while(t<400){
            float *x=obs+NX29*used,*h=bias+NK*used,*r=record+18*used;
            float *offers=options+NK*NF29*used;self.offer(all[0],i,t,x,h,offers,anchor,1);
            bool prefix=t<change[i];
            int opt=prefix||fixed?int(max_element(h,h+18)-h):net->choose(x,h,offers,rand25(),evaluation,1.f);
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
PUBLIC int sharedReplay(int nrow,const int16_t*info,const float*uniforms,const int16_t*trace,const Shared29*net,
                           int16_t*res,int16_t*out,float cutoff,float slope){
    int total=0;n=1;
    for(int b=0;b<nrow;b++){
        int i=info[3*b],j=i^1,q=info[3*b+1],start=info[3*b+2];
        auto log=trace+24*400*b;
        int v[2];v[i]=log[0];v[j]=log[1];reset24(v);
        int choice=-1,begin=0;Choice29 actor;actor.initialize(all[0],i);
        int delivered=0,miss=0,jams=0,stalls=0,stats[2]={};
        for(int t=0;t<400;t++){
            auto z=all[0];auto row=log+24*t;
            if(t<=start&&!same29(z,row,i))return -(1+t);
            int u=row[6];
            if(t>=start){
                u=choice<0?-1:actor.action(z,i,t,choice,t-begin);
                if(u<0){
                    float x[NX29],h[NK],out[NK*NF29],vals[NK];
                    const auto &teachers=orbit29::committee;
                    actor.offer(z,i,t,x,h,out,teachers.team,teachers.n);
                    int ref=max_element(h,h+18)-h;
                    choice=net->choose(x,h,out,0,true,cutoff,vals);
                    if(vals[choice]<vals[ref]+slope)choice=ref;
                    begin=t;
                    stats[0]++;stats[1]+=choice!=ref;
                    u=actor.action(z,i,t,choice,0);if(u<0)u=4;
                }
            }
            int r=peers[q].sample(z,t,1.f,j,uniforms[b*400+t]);
            if(t<start){miss+=row[7]!=r;r=row[7];}
            B acts[2],raw[2][NF];acts[i]=u;acts[j]=r;
            move24(acts,raw[0]);actor.note(z,all[0],i,u,t+1);if(choice>=0&&actor.interrupt(z,all[0],i,u,t+1-begin,choice))choice=-1;
            delivered+=raw[0][5]+raw[1][5];jams+=raw[i][8]+raw[j][8];stalls+=actor.empty>32;
            if(out){auto dst=out+(400*b+t)*4;dst[0]=u;dst[1]=r;dst[2]=delivered;dst[3]=choice;}
        }
        auto f=res+6*b;f[0]=delivered;f[1]=stats[0];f[2]=miss;f[3]=jams;f[4]=stats[1];f[5]=stalls;
        total+=miss;
    }
    return total;
}

static Choice29 unit29;
static int which29=-1,start29=0;
PUBLIC int menuCheck29(const int*buf,int i,int t,int last,const Shared29*net,float*x,float*h,float*options,float*values,int*flags){
    World z{};z.pose[0]=buf[0];z.pose[1]=buf[1];z.hand[0]=buf[2];z.hand[1]=buf[3];z.stage[0]=buf[4];z.stage[1]=buf[5];
    for(int c=0;c<length;c++)z.stock[c]=B(buf[6+c]);
    if(last<0){unit29=Choice29{};which29=-1;unit29.initialize(z,i);}
    else{
        auto y=all[0];
        unit29.note(y,z,i,last,t);
        if(which29>=0&&unit29.interrupt(y,z,i,last,t-start29,which29))which29=-1;
    }
    all[0]=z;
    int a=which29<0?-1:unit29.action(z,i,t,which29,t-start29);
    flags[0]=0;flags[1]=which29;
    if(a>=0)return a;
    auto &teachers=orbit29::committee;
    unit29.offer(z,i,t,x,h,options,teachers.team,teachers.n);
    which29=net->choose(x,h,options,0,true,1.f,values);
    start29=t;
    flags[0]=1;flags[1]=which29;
    a=unit29.action(z,i,t,which29,0);
    return a<0?4:a;
}
