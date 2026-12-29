// Intermittent supply and receipt. On both sides the decisions are about the next service station.
#include "partner26.h"
constexpr int NIN=160,NA=7;
const int shelf[3]={7,12,17};
const int fixedpoint[2][3]={{3,9,23},{5,10,15}};
PUBLIC void setup25(){chart24();assert(width==5&&board[12]==2&&board[3]==8);}
struct Pass{
    int count[2][10]={},since[2]={},dry=0,stuck=0;
    int received[3]={},given[3]={},recent[3]={},lag[3]={};
    int last=-1;int side;
    void initialize(const World&z,int i){
        side=z.pose[i]/4%5==1;
    }
    void note(const World&x,const World&z,int i,int a,int t){
        dry++;last=a;
        for(int k=0;k<3;k++){
            lag[k]++;recent[k]=max(recent[k]-1,0);
            if(x.stock[shelf[k]]!=z.stock[shelf[k]])lag[k]=0;
        }
        stuck=x.pose[i^1]/4==z.pose[i^1]/4?stuck+1:0;
        for(int b=0;b<2;b++){
            int j=b^i;
            since[b]++;int p=x.pose[j],h=x.hand[j],g=z.hand[j],c=p/4+offset[p%4];
            count[b][8]+=z.pose[j]/4!=p/4;
            if(h==g)continue;
            since[b]=0;
            int w=g==3?0:g==5?1:h==3&&board[c]==8?2:g==9&&board[c]==8?3:h==9&&board[c]==7?4:h==3?5:h==5?6:7;
            count[b][w]++;
            if(w>=2&&w<=4)dry=0;
            if(b&&board[c]==2)for(int k=0;k<3;k++)if(shelf[k]==c){
                if(h==1)received[k]++;else given[k]++;
                recent[k]=12;
            }
        }
    }
    int features(const World&z,int i,int t,float*f,float*h){
        int used=0;
        auto add=[&](float x){f[used++]=x;};
        int j=1-i,hand=z.hand[i],mate=z.hand[j],l=min(z.stage[0],z.stage[1]);
        add(side);add(t/400.f);add(t>345);add(t>368);add(t>382);add(min(1.f,(400-t)*.04f));
        for(int k:{i,j}){
            int p=z.pose[k];
            for(int y=1;y<=3;y++)add(p/20==y);
            for(int d=0;d<4;d++)add(p%4==d);
            for(int a:{1,3,5,9})add(z.hand[k]==a);
        }
        int waiting=0,load=0,need=0;
        for(int p:z.stage){
            for(int a:{0,21,22,23})add(p==a);
            add(p<=20);add(min(20,p)/20.f);add(p<=5);add(p<=12);add(p<=2);
            add(max(p-20,0)/3.f);need+=max(0,p-20);
        }
        for(int k=0;k<3;k++){
            int c=shelf[k],g=z.stock[c];
            for(int b:{0,3,5,9})add(g==b);
            add(min(1.f,lag[k]/15.f));add(lag[k]<3);add(recent[k]/12.f);
            add(min(1.f,received[k]*12.f/(t+20.f)));add(min(1.f,given[k]*12.f/(t+20.f)));
            add(received[k]>0);add(given[k]>0);
            add(paths(z.pose[i])[c].d/4.f);add(paths(z.pose[j])[c].d/4.f);
            waiting+=g==5;load+=g==3;
        }
        add(waiting/3.f);add(load/3.f);add(need/6.f);add(need>0);add(l<=20);
        add(l<=20&&waiting==0&&mate!=5);add(max(z.stage[0],z.stage[1])<=20);
        add(max(0,need-load-int(hand==3)-int(mate==3))*.2f);
        for(int b=0;b<2;b++){
            add(min(1.f,since[b]/20.f));add(since[b]>=6);add(since[b]>=15);
            for(int k=0;k<9;k++){
                add(min(1.f,count[b][k]*(k==8?2.f:11.f)/(t+12.f)));
                add(count[b][k]!=0);
            }
        }
        add(min(1.f,dry/26.f));add(min(1.f,stuck/15.f));add(stuck>7);add(stuck>23);
        for(int a=0;a<6;a++)add(a==last);
        for(int k=0;k<3;k++){
            int g=z.stock[shelf[k]];
            float v=hand==1?(g?(!side?1.45f:-.86f):(!side?-.95f:-2.f)):(!g?(side?1.3f:-1.4f):-3.f);
            if(!side&&hand==1&&g==3&&need==0)v-=3.f;
            if(!side&&hand==1&&g==5&&l>20)v-=3.f;
            if(side&&hand==1&&g==3&&need>0)v-=1.f;
            h[k]=hand==9?-50.f:v;
        }
        if(side){
            h[3]=h[4]=hand==1?.95f:-50.f;
            h[5]=hand==1?(l<=20&&mate!=5&&!waiting?1.4f:-.65f):-50.f;
        }else{
            for(int k=0;k<2;k++){
                int v=z.stage[k];
                h[3+k]=hand==3&&v>20?2.65f-(v-21)*.48f:hand==5&&v<=20?2.75f-min(16,v)*.13f:-50.f;
            }
            h[5]=hand==9?3.f:-50.f;
        }
        h[6]=hand==9?-50.f:-.60f;
        return used;
    }
    int action(const World&z,int i,int t,int option,int span){
        if(option==6)return 4;
        int c=option<3?shelf[option]:fixedpoint[side][option-3];
        int a=paths(z.pose[i])[c].first;
        if(a==5){
            if(option<3&&bool(z.stock[c])!=(z.hand[i]==1))return 4;
            if(!side&&option>=3&&option<5&&z.hand[i]==5&&z.stage[option-3]>0)return 4;
        }
        return a;
    }
    bool interrupt(const World&x,const World&z,int i,int a,int span,int option){
        return option==6||a>=4||x.hand[i]!=z.hand[i]||x.hand[i^1]!=z.hand[i^1]||span>=5;
    }
    int partner(const World&z,int j,int t,int k){
        int s=z.pose[j],h=z.hand[j],a=4;
        auto path=paths(s);
        int cold=max(z.stage[0],z.stage[1]),hot=min(z.stage[0],z.stage[1]);
        int saved=0,cnt=0;
        for(int c:shelf){saved+=z.stock[c]==5;cnt+=z.stock[c]==3;}
        int v=z.hand[1-j];
        if(h==9)a=path[23].first;
        else if(s/4%5==1){
            if(h==1){
                bool plate=hot<=20&&v!=5&&!saved&&(hot<=k%3*8+5||cold<=20||cnt>0);
                if(plate)a=path[15].first;
                else if(cnt<2&&cold>20)a=path[(k%3==2||s/4==6)?5:10].first;
            }else{
                int d=100;
                for(int x=0;x<3;x++)if(!z.stock[shelf[x]]){
                    auto p=path[shelf[x]];int w=p.d+(x!=(h==3?(k%2):(k%3)))*(k%4);
                    if(w<d)a=p.first,d=w;
                }
            }
        }else{
            int d=100;
            if(h==1){
                for(int x=0;x<3;x++){
                    int c=shelf[x],g=z.stock[c];
                    if((g==5&&hot<=20)||(g==3&&cold>20)){
                        int v=path[c].d+(g==5?(hot<=k%3*8+5?-6:4):0);
                        if(v<d)d=v,a=path[c].first;
                    }
                }
            }else for(int j=0;j<2;j++){
                int c=design[j],u=z.stage[j];
                if((h==3&&u>20)||(h==5&&u<=20)){
                    int v=path[c].d+(h==5?u/3:3*(u-21));
                    if(v<d)d=v,a=(h==5&&u>0&&path[c].first==5)?4:path[c].first;
                }
            }
        }
        return rand25()<.035f?rg()%5:a;
    }
};
EXEC25(NIN,80,48,NA,16,Pass)
