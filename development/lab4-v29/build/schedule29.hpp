// New semi-Markov policy with episodic estimates of which tasks a partner can finish.
// A single instance per episode. No seed, actor identity, or private state in features.
#ifdef MULTI
#include "tower27.cpp"
#else
#include "orbit27.cpp"
#endif
constexpr int NX29=NIN+480;
using Net29=Policy25<NX29,80,48,24>;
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
    // Optimize before the expected handoff rather than waiting for the kitchen
    // to open the next order. The inputs are observations from this round.
    int extra[6];
    int extend29(const World&z,int i,int t,float*x,float*h,int n){
        int j=1-i,s=z.pose[i],q=z.pose[j],hand=z.hand[i],mate=z.hand[j];
        fill(h+18,h+24,-80.f);
        fill(extra,extra+6,-1);
        auto add=[&](float v){x[n++]=v;};
        auto limit=[](float v){return max(-1.6f,min(1.6f,.12f*v));};
        int busy=0,nclose=0,plates=0,held=0;
        for(int l=0;l<2;l++){
            busy+=z.stage[l]<=20;
            nclose+=z.stage[l]==21;
        }
        for(int c=0;c<length;c++){
            held+=z.stock[c]==3;
            plates+=z.stock[c]==5;
        }
        auto mine=paths(s);
        auto theirs=paths(q);
        // Arrive with a new bowl/ingredient while the previous job finishes.
        if(hand==1){
            for(int k=0;k<2;k++){
                int loc=k?near25(s,dish,ndish):near25(s,food,nfood);
                if(loc<0||mine[loc].d==90)continue;
                bool enabled=k?(!busy&&mate==3&&nclose):(busy==2&&mate==5);
                if(enabled&&h[2*k]<-.6f){
                    extra[2+k]=loc;
                    h[20+k]=-.35f-.084f*mine[loc].d;
                }
            }
        }
        for(int l=0;l<2;l++){
            int pot=design[l],timer=z.stage[l];
            Route a=mine[pot],b=theirs[pot];
            int wait=(timer<=20?max(timer+1,int(b.d)):b.d)-a.d;
            // One-step approach. Stop at the counter when service is not yet legal.
            if((hand==3&&timer<=20&&(mate==5||mate==1||mate==9)&&wait<16)||
                 (hand==5&&timer==21&&mate==3&&wait<14)){
                extra[l]=pot;
                h[18+l]=.45f-.105f*a.d-.138f*max(wait,0)-(mate==1?1.f:0.f);
            }
            int best=900,slot=-1;
            if(hand==1||hand==3||hand==5){
                for(int c=0;c<length;c++){
                    if(board[c]!=2||mine[c].d==90)continue;
                    if(hand==1){
                        int w=z.stock[c];if(!w||!((w==3&&timer>20)||(w==5&&timer<=20)))continue;
                        int k=mine[c].d+paths(mine[c].end)[pot].d;
                        if(k<best)best=k,slot=c;
                    }else{
                        if(z.stock[c]||mine[c].d>7)continue;
                        int k=mine[c].d*3+paths(mine[c].end)[pot].d*2+min(14,int(theirs[c].d));
                        if(k<best)best=k,slot=c;
                    }
                }
            }
            if(slot>=0){
                bool dupe=false;
                for(int d=0;d<12;d++)if(target[d]==slot&&h[d]>-40)dupe=true;
                if(l&&extra[4]==slot)dupe=true;
                if(!dupe){
                    extra[4+l]=slot;
                    h[22+l]=(hand==1?.95f:-.79f)-.1f*mine[slot].d;
                }
            }
            for(int r=0;r<2;r++){
                int y=z.pose[i^r],g=z.hand[i^r],other=z.hand[j^r];
                auto rides=paths(y);
                int dist=rides[pot].d,fa=near25(y,food,nfood),pl=near25(y,dish,ndish);
                int u=rides[fa].d+paths(rides[fa].end)[pot].d;
                int v=rides[pl].d+paths(rides[pl].end)[pot].d;
                int p=z.pose[j^r];int d=paths(p)[pot].d;
                int gap=timer<=20?max(d,timer+1):d;
                int block=paths(y,p/4)[pot].d;
                add(limit(u-dist));add(limit(v-dist));add(limit(dist-d));add(limit(gap-dist));
                add(limit(gap-u));add(limit(gap-v));add(limit(block-dist));add(block>45);
                add(g==3&&timer<=20);add(g==5&&timer==21);add(timer==21&&other==3);
                add(timer<=20&&other==5);add(g==1&&other==5&&gap<=u);
                add(g==1&&other==3&&timer==21&&d<v);add(g==1&&timer<=20&&v<=timer+1);
                add(g==3&&other==5&&timer<=20&&gap<dist+8);add(g==5&&other==3&&timer==21&&d<dist+8);
                add(gap<dist+3);add(timer<=20&&t+gap+10>400);add(t+dist+24>400);
            }
            add(min(2.f,held*.33f));add(min(1.5f,plates*.5f));add(extra[l]>=0);add(extra[l+4]>=0);
            add(extra[l+4]>=0?mine[extra[l+4]].d*.11f:0.f);
            add(extra[l+4]>=0?theirs[extra[l+4]].d*.11f:0.f);
            add(nclose>0&&mate==3);add(busy==2&&mate==5);
        }
        return n;
    }
    int action(const World&z,int i,int t,int option,int span){
        if(option<18)return Seer::action(z,i,t,option,span);
        int c=extra[option-18];
        if(c<0)return -1;
        int u=step25(z.pose[i],z.pose[1-i],c,memo.blocked,memo.jam,memo.still[1]);
        return option<20&&u==5?4:u;
    }


// Compute min-plus synchronized times for every possible assignment of ingredients
// and plating in each pot. Estimates use fixed shortest trajectories, no hidden intent.
    int work29(const World&z,int i,int t,float*x,float*h,int n){
        int s[2]={z.pose[i],z.pose[1-i]},hand[2]={z.hand[i],z.hand[1-i]};
        auto add=[&](float u){x[n++]=u;};
        auto norm=[&](int u){add(.05f*clamp(u,-30,30));};
        auto gap=[&](int u){add(.12f*clamp(u,-14,14));};
        auto td=[&](int u){add(.021f*min(u,84));};
        int o=food[0],b=dish[0],g=pass[0],left=400-t;
        int shelf[4]={};
        for(int w=0;w<2;w++){
            int p=design[w],tick=z.stage[w],need=max(tick-20,0);
            int first[2],plate[2],fill[2],bowl[2],go[2],total[2];
            for(int a=0;a<2;a++){
                int u=s[a],v=s[1-a]/4,l=hand[a];
                auto travel=paths(u),block=paths(u,v);
                int at=travel[p].end;
                auto from=paths(at);
                int d=travel[p].d,del=from[g].d;
                int f=travel[o].d+paths(travel[o].end)[p].d;
                int q=travel[b].d+paths(travel[b].end)[p].d;
                int loop=from[o].d+paths(from[o].end)[p].d;
                int dishes=from[b].d+paths(from[b].end)[p].d;
                int stockO=f,stockB=q;
                for(int c=0;c<length;c++)if(z.stock[c]==3||z.stock[c]==5){
                    int dt=travel[c].d+paths(travel[c].end)[p].d;
                    if(z.stock[c]==3)stockO=min(stockO,dt);
                    else stockB=min(stockB,dt);
                }
                first[a]=l==3?d:stockO+(l==1?0:l==9?travel[g].d+2:4);
                plate[a]=l==5?d:stockB+(l==1?0:l==9?travel[g].d+2:4);
                fill[a]=loop;bowl[a]=dishes;go[a]=del;
                int ready=need?first[a]+(need-1)*loop+20:tick+1;
                int pickup=need?ready-20+dishes:plate[a];
                total[a]=max(ready,pickup)+del;
                norm(d);norm(f);norm(q);norm(del);norm(loop);norm(dishes); // 6
                gap(f-stockO);gap(q-stockB);gap(block[p].d-d);
                gap(block[o].d-travel[o].d);gap(block[b].d-travel[b].d);
                add(block[p].d>=90);add(block[b].d>=90);add(block[o].d>=90); // 14
                norm(first[a]);norm(plate[a]);td(total[a]);td(ready);
                gap(ready-pickup);gap(left-total[a]);add(total[a]<=left);
                add(pickup<=ready);add(l==5&&need==0);add(l==3&&need>0); // 24
                for(int c:{p,o,b,g})add(travel[c].end/4==v);
            }
            int best=999,types[2][3]={{999,999,999},{999,999,999}};
            for(int c=0;c<=need;c++){
                int eta[2]={c?first[0]+(c-1)*fill[0]:0,need-c?first[1]+(need-c-1)*fill[1]:0};
                int ready=need?max(eta[0],eta[1])+20:tick+1;
                for(int a=0;a<2;a++){
                    int take=eta[a]?eta[a]+bowl[a]:plate[a];
                    int duration=max(ready,take)+go[a];
                    best=min(best,duration);
                    for(int side=0;side<2;side++){
                        int kind=eta[side]?0:side==a?1:2;
                        types[side][kind]=min(types[side][kind],duration);
                    }
                }
            }
            td(best);gap(left-best);add(best<=left);add(best+4<=left); // 4
            for(int a=0;a<2;a++){
                for(int j=0;j<3;j++){gap(types[a][j]-best);add(types[a][j]==best);}
                gap(total[a]-best);gap(plate[a]-plate[1-a]);gap(first[a]-first[1-a]);gap(go[a]-go[1-a]);
            } // 24
            for(int u=0;u<4;u++){
                if(u>=ntop){for(int j=0;j<12;j++)add(0);continue;}
                int c=tops[u],l=z.stock[c];
                auto me=paths(s[0])[c],mate=paths(s[1])[c],back=paths(paths(s[0])[p].end)[c];
                int firstPull=me.d+paths(me.end)[p].d;
                int peerPull=mate.d+paths(mate.end)[p].d;
                int loop=back.d+paths(back.end)[p].d;
                int trip=me.d+paths(me.end)[o].d;
                int door=me.d+paths(me.end)[b].d;
                int mark=paths(s[0])[p].d;
                // Compare the same round trip with and without the shortcut.
                int gain=mark+paths(paths(s[0])[p].end)[o].d-trip-loop;
                int gainB=mark+paths(paths(s[0])[p].end)[b].d-door-loop;
                gap(gain);gap(gainB);gap(fill[0]-loop);gap(bowl[0]-loop);
                gap(first[0]-firstPull);gap(first[1]-peerPull);gap(plate[0]-firstPull);gap(plate[1]-peerPull);
                add(me.end/4!=back.end/4);add(l==3&&firstPull<=first[0]);add(l==5&&firstPull<=plate[0]);
                add(gain>0&&need>=2&&hand[0]==3&&!l);
                if(!l&&hand[0]==3&&need>=2&&left>36&&me.d<=4&&me.end/4!=back.end/4)
                    shelf[u]=max(shelf[u],gain);
            }
        }
        return n;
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
        n=extend29(z,i,t,x,h,n);n=work29(z,i,t,x,h,n);assert(n==NX29);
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
            change[i]=evaluation?0:(rg()%100<40?16+rg()%42:(rg()%100<86?60+rg()%237:0));
        }
        reset24(init+2*b);
        Profile29 self;self.initialize(all[0],i);int t=0;
        const bool fixed=frozen&&b%4<2;
        while(t<400){
            float *x=obs+NX29*used,*h=bias+24*used,*r=record+18*used;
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
#define equivalent same29
#define resume25 replay29
#define Fn Net29
#define NIN NX29
#define NA 24
#include "resume25.h"
