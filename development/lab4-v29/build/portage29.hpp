// Development-only overlays over the frozen 432-feature candidate.
#include "berth29.hpp"
static int poscode=0;
static float strength=1.f;
static int delay29=0,until29=400;
PUBLIC void alter29(int code,float scale,int delay,int until){poscode=code;strength=scale;delay29=delay;until29=until;}
struct Wharf:Profile29{
    int streak=0,lastc=-1,run=0,pc=-1,touched=-30,phaset=-30,floorrow=-1;
    int loop[7]={},went[7]={},carried[2][7]={};
    void note(const World&x,const World&z,int i,int a,int t){
        Profile29::note(x,z,i,a,t);
        int j=1-i,u=x.pose[j],p=x.pose[i];
        int c=u/4+offset[u%4],r=p/4+offset[p%4];
        if(x.hand[i]!=z.hand[i]){
            streak=(r==lastc&&t-touched<5)?streak+1:1;
            lastc=r;touched=t;
        }
        if(x.hand[j]!=z.hand[j]){
            run=(c==pc&&t-phaset<5)?run+1:1;
            pc=c;phaset=t;
            for(int b=0;b<rows;b++)if(shelf[b]==c&&z.hand[j]!=1)floorrow=b;
        }
        for(int b=0;b<rows;b++){
            int s=shelf[b];
            loop[b]=max(0,loop[b]-1);
            if(pc==s&&run>=3&&phaset==t)loop[b]=11;
            if(x.hand[j]!=z.hand[j]&&x.hand[j]==1&&c==s)went[b]=t;
            if(c==s&&(x.hand[j]==3||x.hand[j]==5))carried[x.hand[j]==5][b]++;
        }
    }
    int features(const World&z,int i,int t,float*x,float*h){
        int d=Profile29::features(z,i,t,x,h);
        if(t<delay29||t>=until29||!poscode)return d;
        int j=i^1,me=z.hand[i],mate=z.hand[j],lo=min(z.stage[0],z.stage[1]),hi=max(z.stage[0],z.stage[1]);
        auto src=paths(z.pose[i]),dst=paths(z.pose[j]);
        int plates=0,veg=0,need=max(0,int(z.stage[0])-20)+max(0,int(z.stage[1])-20);
        for(int r=0;r<rows;r++){
            int obj=z.stock[shelf[r]];
            plates+=obj==5;veg+=obj==3;
        }
        bool request=lo<=20&&mate!=5, eat=hi>20;
        int toplate=src[dish[0]].d;
        if(side){
            if(me==1){
                if(poscode&8){
                    if(request&&!plates){
                        h[9]+=strength*(lo<=10?2.1f:1.4f);h[8]-=strength*1.2f;
                    }else if((mate==5||plates)&&!request)h[9]-=strength*1.5f;
                }
                if(poscode&16){
                    int soon=max(0,min(z.stage[0],z.stage[1])-20);
                    if(!(request||plates||mate==5)&&soon==1&&veg+(mate==3)>=1){
                        h[9]+=strength*(toplate>4?4.0f:2.8f);
                        h[8]-=strength*.45f;
                    }
                }
                if(poscode&32){
                    if(mate!=5&&!plates&&request&&lo<min(20,toplate+7))h[9]+=strength*3.6f;
                    if(eat&&!veg&&mate!=3&&!(request&&!plates))h[8]+=strength*2.7f;
                }
                if(poscode&512){
                    if(veg>=1&&veg+(mate==3)>=min(2,need))h[8]-=strength*2.3f;
                    if(plates+(mate==5)>=1)h[9]-=strength*2.3f;
                }
            }
        }else if(me==3||me==5){
            if((poscode&4)&&((me==3&&eat)||(me==5&&lo<=20)))for(int k=8;k<10;k++)h[k]+=strength*3.1f;
            if(poscode&16)for(int k=8;k<10;k++){
                int b=potorder[k-8],p=z.stage[b],t0=src[design[b]].d;
                h[k]-=strength*(me==3?.51f*(t0+5*(p-21)):.48f*max(t0,p+1));
            }
            if(poscode&32)for(int k=8;k<10;k++){
                int b=potorder[k-8],p=z.stage[b],t0=src[design[b]].d;
                int next=paths(src[design[b]].end)[pass[0]].d;
                float v=0,n=0;
                for(int r=0;r<rows;r++){
                    float w=1.f+2.f*sends[r][0];
                    v+=w*pickdist[0][r][b];n+=w;
                }
                h[k]+=strength*(2.5f-(me==3?.32f*(t0+v/n+(p-21)*4):.29f*(max(t0,p+1)+next)));
            }
        }
        for(int a=0;a<rows;a++){
            int c=target[a],r=c/width-1,w=z.stock[c],u=src[c].d,v=dst[c].d;
            bool can=(me==1)==bool(w);
            auto add=[&](float amount){h[a]+=amount*strength;};
            if(side){
                if(me==1&&w){
                    bool desired=(w==5&&request)||(w==3&&eat);
                    if(poscode&1)if(t-ownput[r]<=2&&desired)add(-3.2f);
                    if(poscode&2)if(t-ownput[r]<=min(8,v+3)&&desired)add(-3.2f);
                    if(poscode&4)if(desired&&v<=u+2)add(-2.9f);
                    if(poscode&64)if(desired&&v<=u+2&&mate==1)add(-3.8f);
                    if(poscode&128)if(loop[r]&&run>=3)add(8.f);
                    if(poscode&256)if(w==3&&!eat&&request&&mate!=5)add(1.6f);
                    if(poscode&1024)if(desired&&t-ownput[r]<=3&&w==5)add(-4.f);
                    if(poscode&2048)if(desired&&c==lastc&&streak>=2)add(-6.f);
                }else if(me!=1&&!w){
                    bool desired=(me==5&&request)||(me==3&&eat);
                    if((poscode&4096)&&desired&&mate==1)add(.65f*min(3,max(-2,4-max(u,v))));
                    if((poscode&8192)&&desired&&mate==1)add(v<=2&&u<=2?2.3f:v==1&&u<=4?1.f:0.f);
                    if((poscode&16384)&&desired){
                        int freq=gets[r][me==5]-sends[r][me==5];
                        add(min(3,max(-1,freq))*.54f);
                    }
                    if((poscode&32768)&&desired){
                        int freq=gets[r][0]+gets[r][1]-sends[r][0]-sends[r][1];
                        add(min(3,max(-1,freq))*.54f);
                    }
                    if((poscode&65536)&&desired&&mate==1) add((eta[r]>1&&v<=u+1&&v+2>=u?1.4f:0.f)+(v<=3?(.66f-.2f*v):0.f));
                    if((poscode&131072)&&me==5&&request){
                        int p=z.stage[0]<=z.stage[1]?0:1;
                        add(.44f*(4-pickdist[0][r][p])-.13f*max(v,u));
                    }
                    if((poscode&262144)&&me==3&&eat){
                        int p=z.stage[0]<=20?1:z.stage[1]<=20?0:z.stage[0]<=z.stage[1]?0:1;
                        add(.38f*(4-pickdist[0][r][p])-.19f*pickdist[1][r][0]);
                    }
                    if((poscode&524288)&&me==5&&request) add(2.f);
                    if((poscode&1048576)&&desired&&me==5) add((dst[c].d<=2&&mate==1?1.1f:0.f)+min(3,max(-1,gets[r][1]-sends[r][1]))*.74f);
                }
            }else{
                if(me==1&&w){
                    bool desired=(w==5&&lo<=20)||(w==3&&eat);
                    if((poscode&8)&&desired)add(2.4f);
                    if((poscode&64)&&w==5&&lo<=8)add(2.6f);
                    if((poscode&128)&&w==3&&eat&&lo>=9)add(2.6f);
                    if((poscode&256)&&w==5&&lo<=20)add(.39f*(10-lo));
                    if((poscode&512)&&desired)add(.53f*(4-u));
                    if((poscode&1024)&&!desired)add(-4.f);
                    if((poscode&2048)&&desired&&u<=2&&mate==1&&v<=2)add(5.f);
                }else if(me==1&&!w&&(mate==3||mate==5)){
                    bool desired=(mate==5&&lo<=20)||(mate==3&&eat);
                    bool free=!plates&&(!veg||!eat);
                    if((poscode&4096)&&desired&&free)add(.7f*(4-max(u,v)));
                    if((poscode&8192)&&desired&&free)add((u<=4&&v<=2)?2.8f:0.f);
                    if((poscode&16384)&&desired&&free){
                        int freq=sends[r][mate==5];
                        add(min(3,freq)*.72f);
                    }
                    if((poscode&32768)&&desired&&free)add(.95f*(4-v));
                    if((poscode&65536)&&desired&&free)add((eta[r]>0&&v<=u+1&&v+2>=u?1.4f:0.f)+(v<=3?(.66f-.2f*v):0.f));
                    if((poscode&131072)&&desired&&free)add(1.4f*(3-pickdist[1][r][mate==5]));
                }
            }
        }
        return d;
    }
    int action(const World&z,int i,int t,int option,int span){
        int a=Profile29::action(z,i,t,option,span);
        if(a<0||t<delay29||t>=until29||!poscode)return a;
        int j=1-i,x=z.pose[i],y=z.pose[j],u=x/4+offset[x%4],v=y/4+offset[y%4];
        int me=z.hand[i],mate=z.hand[j],lo=min(z.stage[0],z.stage[1]),hi=max(z.stage[0],z.stage[1]);
        if(!side){
            if(i==1&&(poscode&3)&&u==v&&u%width==width/2&&me==1&&!z.stock[u]){
                if((mate==3&&hi>20)||(mate==5&&lo<=20)){
                    if((poscode&1)||a==4)return 5;
                }
            }
        }else if(i==1&&(poscode&2097152)&&u==v&&u%width==width/2&&mate==1&&me!=1&&z.stock[u])return 5;
        return a;
    }
};
#undef forkmemory
#undef resume25
#define forkmemory Wharf
#define resume25 portageReplay
#define equivalent portageEqual
#include "resume25.h"

