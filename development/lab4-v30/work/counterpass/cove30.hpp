// Short paired screens only. The packaged controller is separate NumPy/Python.
#include "portage29.hpp"
struct Cove30:Wharf{
    int features(const World&z,int i,int t,float*x,float*h){
        int d=Profile29::features(z,i,t,x,h);
        if(t<delay29||t>=until29||!poscode)return d;
        int j=1-i,me=z.hand[i],mate=z.hand[j],lo=min(z.stage[0],z.stage[1]),hi=max(z.stage[0],z.stage[1]);
        auto src=paths(z.pose[i]),other=paths(z.pose[j]);
        int veg=0,plates=0;
        for(int r=0;r<rows;r++){
            int g=z.stock[shelf[r]]; veg+=g==3;plates+=g==5;
        }
        int p=z.stage[0]<=z.stage[1]?0:1,pp=design[p];
        auto test=[&](int id){return !!(poscode&(1<<id));};
        auto add=[&](int a,float v){h[a]+=strength*v;};
        if(side){
            if(me==1){
                bool request=lo<=20&&mate!=5;
                bool soon=lo==21&&mate!=5&&(veg+(mate==3));
                if(test(0)){
                    for(int a=0;a<rows;a++){
                        int c=target[a],r=c/width-1;
                        if(z.stock[c]&&loop[r]&&run>=3)add(a,8.f);
                    }
                }
                if(test(1)){
                    if(request&&!plates){add(9,lo<=10?2.1f:1.4f);add(8,-1.2f);}
                    else if((plates||mate==5)&&!request)add(9,-1.5f);
                }
                if(test(2)&&soon&&!plates){add(9,src[dish[0]].d>4?4.f:2.8f);add(8,-.45f);}
                if(!plates&&(request||soon)){
                    int onset=lo;
                    if(soon){
                        int t0=mate==3?int(other[pp].d):150;
                        for(int r=0;r<rows;r++)if(z.stock[shelf[r]]==3)
                            t0=min(t0,int(other[shelf[r]].d)+pickdist[0][r][p]);
                        onset=20+t0;
                    }
                    int dplate=src[dish[0]].d,dfirst=src[food[0]].d;
                    auto plate=paths(src[dish[0]].end),crop=paths(src[food[0]].end);
                    int dt=150,via=150,slot=150;
                    for(int r=0;r<rows;r++){
                        int c=shelf[r];if(z.stock[c])continue;
                        slot=min(slot,plate[c].d+pickdist[0][r][p]);
                        via=min(via,dfirst+crop[c].d+pickdist[1][r][1]);
                    }
                    dt=dplate+slot;via+=slot;
                    int extra=max(0,via-onset)-max(0,dt-onset);
                    int addwork=hi>20&&!veg&&mate!=3?5:2;
                    bool risk=onset<72&&extra>=addwork;
                    if(test(3)&&risk)add(9,soon?3.75f:2.6f);
                    if(test(4)&&risk&&soon)add(9,4.1f);
                    if(test(5)&&risk&&request)add(9,3.2f);
                    if(test(6)&&soon&&via>onset-2&&onset<56)add(9,4.4f);
                    if(test(7)&&request&&lo<=9)add(9,5.6f);
                    if(test(8)&&onset<50)add(9,min(5.f,max(-1.f,.55f*(extra-addwork+1.f))));
                    if(test(9)&&risk&&hi>20&&veg>0)add(9,5.3f);
                    if(test(10)&&risk&&dt>onset-7)add(9,4.f);
                    if(test(11)&&risk&&dplate>dfirst)add(9,4.f);
                    if(test(12)&&t>350&&onset<40)add(9,7.f);
                    if(test(13)&&risk&&memo.total[1][3]>0)add(9,3.75f);
                    if(test(14)&&risk&&memo.total[1][3]<1)add(9,3.75f);
                    if(test(15)&&risk&&mate==3)add(9,4.2f);
                }
                if(test(16)&&request&&plates==1&&mate!=5&&memo.since>23){
                    for(int a=0;a<rows;a++){
                        int c=target[a],r=c/width-1;
                        if(z.stock[c]==5&&other[c].d>3&&lag[r]>20)add(a,4.f);
                    }
                }
            }else if(me==5){
                for(int a=0;a<rows;a++){
                    int c=target[a],r=c/width-1;if(z.stock[c])continue;
                    int p0=src[c].d,p1=other[c].d;
                    if(test(17)&&mate==1&&p1<=p0+1&&p0<=2&&p1<=2)add(a,2.3f);
                    if(test(18)&&lo<=20&&mate==1&&eta[r]>0)add(a,1.25f*min(3,max(0,4-max(p0,p1))));
                    if(test(19)&&mate==1&&lo<=20)add(a,.35f*(8-max(p0,p1)-pickdist[0][r][p]));
                    if(test(20)&&lo<=20&&p0<=2&&p1<=2&&mate==1&&memo.since>=22)add(a,6.5f);
                }
            }
        }else if(me==1){
            // Estimate the earliest delivery through each plated and two-item route.
            int best=150;
            int one[7],chain[7],feed[7];fill(one,one+rows,150);fill(chain,chain+rows,150);fill(feed,feed+rows,150);
            for(int a=0;a<rows;a++){
                int c=target[a];if(z.stock[c]!=5)continue;
                int r=c/width-1;
                for(int b=0;b<2;b++){
                    if(z.stage[b]>20)continue;
                    auto route=paths(src[c].end)[design[b]];int tail=paths(route.end)[pass[0]].d;
                    one[a]=min(one[a],max(src[c].d+pickdist[0][r][b],z.stage[b]+1)+tail);
                    best=min(best,one[a]);
                }
            }
            for(int a=0;a<rows;a++){
                int c=target[a],r=c/width-1,kind=z.stock[c];
                if(kind==3&&hi>20){
                    for(int b=0;b<2;b++){
                        if(z.stage[b]<=20)continue;
                        auto route=paths(src[c].end)[design[b]];
                        int away=src[c].d+route.d;
                        feed[a]=min(feed[a],away);
                        for(int s=0;s<rows;s++){
                            int u=shelf[s];if(z.stock[u]!=5)continue;
                            int k=1-b;
                            if(z.stage[k]>20)continue;
                            auto link=paths(route.end)[u],serve=paths(link.end)[design[k]];
                            int finish=max(away+link.d+serve.d,z.stage[k]+1)+paths(serve.end)[pass[0]].d;
                            chain[a]=min(chain[a],finish);
                        }
                    }
                }
            }
            int dual=*min_element(chain,chain+rows);
            int low=*min_element(feed,feed+rows);
            for(int a=0;a<rows;a++){
                int c=target[a],r=c/width-1,g=z.stock[c];
                if(g==3&&hi>20){
                    if(test(1)&&lo>=9)add(a,2.6f);
                    if(test(3)&&lo>=10&&feed[a]<=7)add(a,3.5f);
                    if(test(4)&&lo>=10&&feed[a]<=lo-2&&lo<=20)add(a,3.f);
                    if(test(5)&&lo>=10&&feed[a]<=lo-3&&lo<=20&&plates==0)add(a,3.f);
                    if(test(6)&&lo>20)add(a,3.6f);
                    if(test(7)&&chain[a]<=best+2&&best<100)add(a,5.5f);
                    if(test(8)&&lo>=10&&!plates)add(a,3.8f);
                    if(test(9)&&feed[a]<=7&&!plates&&mate!=5)add(a,4.6f);
                    if(test(10)&&lo>=10&&memo.since>18)add(a,3.f);
                    if(test(11)&&lo>=10&&feed[a]==low&&!plates)add(a,3.2f);
                    if(test(12)&&chain[a]==dual&&best<100&&dual<=best+5)add(a,7.5f);
                    if(test(13)&&lo>=10&&other[c].d<=2)add(a,4.3f);
                    if(test(14)&&lo>=10&&t<342&&feed[a]<=9)add(a,4.1f);
                    if(test(15)&&lo>=10&&mate==1&&other[c].d<=3)add(a,4.2f);
                }
                if(g==5&&lo<=20){
                    if(test(2))add(a,.39f*(10-lo));
                    if(test(16)&&one[a]==best&&dual>best+4)add(a,3.5f);
                    if(test(17)&&one[a]==best&&dual>best+4&&lo<=8)add(a,4.7f);
                    if(test(18)&&one[a]==best&&dual>best+4&&lo<=12&&!veg)add(a,4.5f);
                    if(test(19)&&one[a]==best&&lo<=12&&hi<=20)add(a,3.8f);
                    if(test(20)&&one[a]==best&&t+best<=400&&t+best>391)add(a,8.f);
                    if(test(21)&&one[a]==best&&lo<=9&&other[c].d<=2)add(a,4.f);
                    if(test(22)&&lo<=15&&memo.since>=21)add(a,4.f);
                    if(test(23)&&lo<=20&&dual<=best+2)add(a,-2.8f);
                }
            }
        }
        return d;
    }
    int action(const World&z,int i,int t,int option,int span){
        int a=Profile29::action(z,i,t,option,span);
        if(side||a<0||t<delay29||t>=until29||!poscode)return a;
        int j=1-i,x=z.pose[i],y=z.pose[j],u=x/4+offset[x%4],v=y/4+offset[y%4];
        int me=z.hand[i],mate=z.hand[j],lo=min(z.stage[0],z.stage[1]),hi=max(z.stage[0],z.stage[1]);
        if(i==1&&u==v&&u%width==width/2&&me==1&&!z.stock[u]){
            if((mate==3&&hi>20)||(mate==5&&lo<=20)){
                if(poscode&1)return 5;
                if((poscode&(1<<24))&&a==4)return 5;
                if((poscode&(1<<25))&&memo.still[1]<4)return 5;
                if((poscode&(1<<26))&&mate==5)return 5;
                if((poscode&(1<<27))&&t>286)return 5;
                if((poscode&(1<<28))&&memo.total[1][5]>=5)return 5;
            }
        }
        return a;
    }
};
#undef forkmemory
#undef resume25
#undef equivalent
#define forkmemory Cove30
#define resume25 coveReplay
#define equivalent coveEqual
#include "resume25.h"

