// Two separated wings with seven transfer points. Coordinate intent placement and order throughput.
#include "partner26.h"
constexpr int NIN=248,NA=11;
const int shelf[7]={13,22,31,40,49,58,67};
const int fixedpoint[2][3]={{6,78,7},{45,9,-1}};
PUBLIC void setup25(){chart24();assert(width==9&&board[13]==2&&board[78]==8&&board[45]==4);}
struct Long{
    Memo memo{};
    int lag[7]={},received[7][2]={},given[7][2]={},recent[7]={},side=0,last=-1;
    void initialize(const World&z,int i){side=z.pose[i]/4%9<4;}
    void note(const World&x,const World&z,int i,int a,int t){
        memo.watch(x,z,i,a);last=a;
        int j=1-i,ph=x.pose[j],c=ph/4+offset[ph%4];
        for(int k=0;k<7;k++){
            lag[k]++;recent[k]=max(recent[k]-1,0);
            if(x.stock[shelf[k]]!=z.stock[shelf[k]])lag[k]=0;
            if(c==shelf[k]&&x.hand[j]!=z.hand[j]){
                if(x.hand[j]==1)received[k][z.hand[j]==5]++;
                else given[k][x.hand[j]==5]++;
                recent[k]=22;
            }
        }
    }
    int features(const World&z,int i,int t,float*f,float*h){
        int used=0;
        auto add=[&](float x){f[used++]=x;};
        int j=1-i,hand=z.hand[i],mate=z.hand[j],l=min(z.stage[0],z.stage[1]),hot=z.stage[1]<z.stage[0];
        add(side);add(t/400.f);add(t>350);add(t>370);add(t>386);add(min(1.f,(400-t)*.025f));
        for(int k:{i,j}){
            int p=z.pose[k],y=p/36,col=p/4%9;
            add((y-4)*.3333f);add((col-4)*.3333f);
            for(int v=1;v<=7;v++)add(y==v);
            for(int v=1;v<=3;v++)add(min(col,8-col)==v);
            for(int d=0;d<4;d++)add(p%4==d);
            for(int a:{1,3,5,9})add(z.hand[k]==a);
        }
        int waiting=0,load=0,need=0;
        for(int p:z.stage){
            for(int a:{0,21,22,23})add(p==a);
            add(p<=20);add(min(20,p)/20.f);add(p<=5);add(p<=12);add(p<=2);
            add(max(p-20,0)/3.f);need+=max(0,p-20);
        }
        auto mine=paths(z.pose[i]);auto theirs=paths(z.pose[j]);
        for(int k=0;k<7;k++){
            int c=shelf[k],g=z.stock[c];
            for(int b:{0,3,5,9})add(g==b);
            add(min(1.f,lag[k]/26.f));add(lag[k]<4);add(recent[k]/22.f);
            for(int r=0;r<2;r++){
                add(min(1.f,received[k][r]*25.f/(t+30.f)));
                add(min(1.f,given[k][r]*25.f/(t+30.f)));
            }
            add(mine[c].d/10.f);add(theirs[c].d/10.f);
            add(mine[c].d<=3);add(theirs[c].d<=3);
            waiting+=g==5;load+=g==3;
        }
        add(waiting/2.f);add(load/3.f);add(need/6.f);add(need>0);add(l<=20);
        add(l<=20&&waiting==0&&mate!=5);add(max(z.stage[0],z.stage[1])<=20);
        add(max(0,need-load-int(hand==3)-int(mate==3))*.2f);
        for(int b=0;b<2;b++){
            add(min(1.f,memo.hold[b]/24.f));add(memo.hold[b]>=9);add(memo.hold[b]>=19);
            add(min(1.f,memo.still[b]/16.f));add(memo.still[b]>=6);add(memo.still[b]>=15);
            for(int k=0;k<7;k++){
                add(min(1.f,memo.total[b][k]*(k==6?1.5f:14.f)/(t+14.f)));
                add(memo.total[b][k]!=0);
            }
        }
        add(min(1.f,memo.since/32.f));add(memo.since>26);add(memo.since>43);
        for(int a=0;a<6;a++)add(a==last);
        for(int k=0;k<7;k++){
            int g=z.stock[shelf[k]],d=mine[shelf[k]].d;
            float v=hand==1?(g?(!side?2.7f:-1.7f):(!side?-1.5f:-3.f)):(!g?(side?2.8f:-2.2f):-4.f);
            v-=.55f*d;
            if(!side&&hand==1&&g==3&&need==0)v-=4.8f;
            if(!side&&hand==1&&g==5)v+=l>20?-5.f:l<7?1.5f:0.f;
            if(side&&hand==1&&g==3&&need>0)v-=2.f;
            if(side&&hand!=1&&!g)v-=.17f*abs(k-(hand==5?(hot?6:0):(z.stage[0]>20?0:6)));
            h[k]=hand==9?-50.f:v;
        }
        if(side){
            h[7]=hand==1?1.85f-.22f*mine[45].d-(load>=need&&need>0?1.f:0.f):-50.f;
            h[8]=hand==1?((l<=20&&mate!=5&&!waiting?2.9f:-1.65f)-.22f*mine[9].d):-50.f;
            h[9]=-50.f;
        }else{
            for(int k=0;k<2;k++){
                int v=z.stage[k],d=mine[design[k]].d;
                h[k+7]=hand==3&&v>20?4.1f-(v-21)*.55f-.32f*d:hand==5&&v<=20?4.4f-max(d,v)*.32f:-50.f;
            }
            h[9]=hand==9?4.f:-50.f;
        }
        h[10]=hand==9?-50.f:-1.6f;
        return used;
    }
    int action(const World&z,int i,int t,int option,int span){
        if(option==10)return 4;
        int c=option<7?shelf[option]:fixedpoint[side][option-7];if(c<0)return 4;
        int a=paths(z.pose[i])[c].first;
        if(a==5){
            if(option<7&&bool(z.stock[c])!=(z.hand[i]==1))return 4;
            if(!side&&option>=7&&option<9&&z.hand[i]==5&&z.stage[option-7]>0)return 4;
        }
        return a;
    }
    bool interrupt(const World&x,const World&z,int i,int a,int span,int option){
        return option==10||a>=4||x.hand[i]!=z.hand[i]||x.hand[i^1]!=z.hand[i^1]||span>=6;
    }
    int partner(const World&z,int j,int t,int k){
        int s=z.pose[j],h=z.hand[j],a=4;
        auto path=paths(s);
        int cold=max(z.stage[0],z.stage[1]),hot=min(z.stage[0],z.stage[1]);
        int saved=0,cnt=0;
        for(int c:shelf){saved+=z.stock[c]==5;cnt+=z.stock[c]==3;}
        int v=z.hand[1-j];
        if(h==9)a=path[7].first;
        else if(s/4%9<4){
            if(h==1){
                bool plate=hot<=20&&v!=5&&!saved&&(hot<=k%3*6+7||cold<=20||cnt>0);
                if(plate)a=path[9].first;
                else if(cnt<=k%2+1&&cold>20)a=path[45].first;
            }else{
                int d=100;
                for(int x=0;x<7;x++)if(!z.stock[shelf[x]]){
                    auto p=path[shelf[x]];int w=p.d+abs(x-(h==3?(k%4+2):k%3))*(k%3);
                    if(w<d)a=p.first,d=w;
                }
            }
        }else{
            int d=100;
            if(h==1){
                for(int x=0;x<7;x++){
                    int c=shelf[x],g=z.stock[c];
                    if((g==5&&hot<=20)||(g==3&&cold>20)){
                        int v=path[c].d+(g==5?(hot<=k%3*7+7?-6:4):0);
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
        return rand25()<.038f?rg()%5:a;
    }
};
EXEC25(NIN,80,48,NA,16,Long)
