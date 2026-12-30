// Scratch simulation of within-episode alternative scheduling. Do not ship the simulator.
#define MULTI
#include "eager29.hpp"
#undef forkmemory
#undef Fn
#undef NA
#undef NIN
#undef resume25
#undef equivalent
struct Coach29:Profile29 {
    int edits=0,choices=0,me=0,other=0,previous=-1,leg=0,cycle=0;
    void observe(const World&z,const World&y,int i,int a,int t){
        note(z,y,i,a,t);
        int j=i^1;
        if(z.hand[i]==9&&y.hand[i]==1&&board[z.pose[i]/4+offset[z.pose[i]%4]]==7)me++;
        if(z.hand[j]==9&&y.hand[j]==1&&board[z.pose[j]/4+offset[z.pose[j]%4]]==7)other++;
        if(z.hand[i]!=y.hand[i])leg=0;else leg++;
        if(z.stage[1]>20&&y.stage[1]==19)cycle=t;
        previous=a;
    }
    int select(const World&z,int i,int t,int opt,float*h,int cfg)const{
        if(!cfg||t>=375)return opt;
        int j=1-i,s=z.pose[i]/4,q=z.pose[j]/4,l=z.stage[1],hand=z.hand[i],mate=z.hand[j];
        if(hand!=1 && hand!=3)return opt;
        int wall[]={12,21,30,39},w=0,count=0;
        for(int a=0;a<4;a++){w|=(z.stock[wall[a]]==3)<<a;count+=z.stock[wall[a]]==3;}
        int code=cfg%100,g=cfg/100%100;
        if(g==1&&!(l<=20&&mate==5))return opt;
        if(g==2&&!(l<=20||mate==9))return opt;
        if(g==3&&!(other>0))return opt;
        if(g==4&&!(other==0))return opt;
        if(g==5&&!(me>0))return opt;
        if(g==6&&!(t>=220))return opt;
        if(g==7&&!(t<220))return opt;
        if(g==8&&!(mate==1))return opt;
        if(g==9&&!(mate==3))return opt;
        if(g==10&&!(mate==5))return opt;
        if(g==11&&!(mate==5||mate==9))return opt;
        if(g==12&&!(q%9>=6))return opt;
        if(g==13&&!(q%9<=4))return opt;
        if(g==14&&!(l==23))return opt;
        if(g==15&&!(l<=20&&mate==1))return opt;
        if(g==16&&other>me)return opt;
        if(g==17&&other<=me)return opt;
        if(g==18&&!(memo.still[1]>=2))return opt;
        if(g==19&&!(memo.still[1]<2))return opt;
        if(g==20&&!(cycle>0))return opt;
        if(code>0&&code<=12&&hand==3&&s==10&&opt>=6&&opt<=9&&count<=1){
            const int preference[]={0,6789,6879,7689,7869,8679,8769,8967,7968,9687,9876,6978,9768};
            int n=preference[code];
            for(int k:{1000,100,10,1}){int a=n/k%10;if(h[a]>-40&&!z.stock[wall[a-6]])return a;}
        }
        if(code>=13&&code<=24&&hand==1&&s==31&&opt>=6&&opt<=9){
            const int preference[]={0,6789,6879,7689,7869,8679,8769,8967,7968,9687,9876,6978,9768};
            int n=preference[code-12];
            for(int k:{1000,100,10,1}){int a=n/k%10;if(h[a]>-40&&z.stock[wall[a-6]]==3)return a;}
        }
        if(hand==3&&s==10){
            bool shelf=opt>=6&&opt<=9;
            if(code>=25&&code<=28&&shelf&&count>=code-25&&h[4]>-40)return 4;
            if(code>=29&&code<=31&&shelf&&count>=code-29&&h[19]>-40)return 19;
            if(code>=32&&code<=34&&!shelf&&count<code-31){
                for(int a:{8,7,6})if(h[a]>-40&&!z.stock[wall[a-6]])return a;
            }
            if(code>=35&&code<=37&&!shelf&&count<code-34){
                for(int a:{6,7,8})if(h[a]>-40&&!z.stock[wall[a-6]])return a;
            }
        }
        if(code==38&&opt==2&&l<=20&&s==31&&h[0]>-40)return 0;
        if(code==39&&opt==0&&l<=20&&s==31&&h[2]>-40)return 2;
        if(code==40&&opt==2&&l<=20&&h[0]>-40)return 0;
        if(code==41&&opt==0&&l<=20&&h[2]>-40)return 2;
        if(code==42&&opt==3&&h[4]>-40)return 4;
        if(code==43&&opt==3&&h[19]>-40)return 19;
        if(hand==1&&s==31&&h[0]>-40&&opt>=6&&opt<=9){
            if((code==44&&l==21)||(code==45&&l<=20)||(code==46&&l==22))return 0;
        }
        if(code==47&&opt==0&&s==31&&count>0&&l>20&&h[8]>-40&&z.stock[30]==3)return 8;
        if(code==48&&opt==3&&s%9<=4&&h[4]>-40)return 4;
        if(code==49&&opt==3&&s%9<=4&&h[19]>-40)return 19;
        if(code==50&&hand==3&&s==10&&opt==3&&h[19]>-40)return 19;
        if(code>=51&&code<=55&&hand==3&&s==10&&l<=20&&count>=2&&opt>=6&&opt<=9&&l<=(code-51)*4&&h[19]>-40)return 19;
        return opt;
    }
};
PUBLIC int coach29(int rows,const int16_t*info,const float*draw,const int16_t*trace,const Net29*net,int16_t*result,int16_t*out,int config){
    n=1;int miss=0;
    for(int b=0;b<rows;b++){
        int i=info[3*b],j=1-i,q=info[3*b+1],start=info[3*b+2];
        auto hist=trace+400*24*b;
        int v[2];v[i]=hist[0];v[j]=hist[1];
        reset24(v);
        Coach29 ai;ai.initialize(all[0],i);
        int pick0=-1,begin=0,score=0,stuck=0,cold=0,jams=0,twice=0,last=0,when=400;
        for(int t=0;t<400;t++){
            auto z=all[0];auto f=hist+24*t;
            int a=f[6],u=f[7];
            if(t<=start&&!same29(z,f,i))return -(t+1);
            if(t>=start){
                a=pick0<0?-1:ai.action(z,i,t,pick0,t-begin);
                if(a<0){
                    float x[NX29+16],h[24];
                    ai.features(z,i,t,x,h);
                    pick0=net->choose(x,h,0,true);
                    if((stuck>=3&&stuck%4==3)||cold>=28&&cold%5==3||twice>=7&&t%5==0){
                        h[pick0]-=100.f;int alt=net->choose(x,h,0,true);
                        h[pick0]+=100.f;if(h[alt]>-40.f)pick0=alt;
                    }
                    int o=ai.select(z,i,t,pick0,h,config);
                    if(o!=pick0)ai.edits++,when=min(when,t);
                    pick0=o;
                    begin=t;a=ai.action(z,i,t,pick0,0);ai.choices++;
                    if(a<0)a=4;
                }
                u=peers[q].sample(z,t,1.f,j,draw[b*400+t]);
            }
            B actions[2],raw[2][NF];
            actions[i]=a;actions[j]=u;
            move24(actions,raw[0]);
            ai.observe(z,all[0],i,a,t+1);
            if(t>=start&&ai.interrupt(z,all[0],i,a,t+1-begin,pick0))pick0=-1;
            score+=raw[0][5]+raw[1][5];if(raw[0][5]+raw[1][5])last=t;
            jams+=raw[i][8];
            twice=raw[i][8]?twice+1:0;
            stuck=all[0].pose[i]==z.pose[i]&&all[0].hand[i]==z.hand[i]?stuck+1:0;
            bool act=raw[0][2]||raw[1][2]||raw[0][4]||raw[1][4]||raw[0][5]||raw[1][5];
            cold=act?0:cold+1;
            if(out){auto y=out+(400*b+t)*4;y[0]=a;y[1]=u;y[2]=score;y[3]=pick0;}
        }
        auto y=result+8*b;y[0]=score;y[1]=ai.edits;y[2]=when;y[3]=jams;y[4]=ai.me;y[5]=ai.other;y[6]=last;y[7]=ai.choices;
    }
    return miss;
}
