// Track completed legs and use kitchen-distance costs to estimate who can finish next.
struct Pace : Look{
    int visits[2][4]={},lagtot[2][4]={},success[2][4]={},lasttime[2][4]={},lagmax[2][4]={};
    int touched[2][4][2]={},received[2][4]={},recent[2][4]={},deposits[2][4]={};
    int served[2][2][2]={},at[2][2]={},lastpot[2]={-1,-1},shelfdelay[4]={};
    int gotfrom[2]={-1,-1},anchor[2]={-1,-1};
    void note(const World&x,const World&z,int i,int a,int t) {
        for(int b=0;b<2;b++){
            int j=i^b,s=x.pose[j],h=x.hand[j],u=z.hand[j];
            if(h==u)continue;
            int c=s/4+offset[s%4],k=h==1?0:h==3?1:h==5?2:3;
            int l=leg[b]+1;
            visits[b][k]++;lagtot[b][k]+=l;lagmax[b][k]=max(lagmax[b][k],l);lasttime[b][k]=t;
            if(h==1?(board[c]==4||board[c]==6):board[c]==8||board[c]==7)success[b][k]++;
            if(board[c]==8) {
                int n=pot[c];served[b][n][h==5]++;lastpot[b]=n;at[b][n]=t;
            }
            if(h==1){gotfrom[b]=c;}
            for(int n=0;n<ntop;n++)if(tops[n]==c) {
                recent[b][n]=t;
                if(h==1){received[b][n]++;if(anchor[1-b]==n)touched[b][n][0]++;}
                else{deposits[b][n]++;anchor[b]=n;touched[b][n][1]+=(gotfrom[b]==c);}
            }
        }
        for(int n=0;n<ntop;n++)shelfdelay[n]=x.stock[tops[n]]==z.stock[tops[n]]?shelfdelay[n]+1:0;
        Look::note(x,z,i,a,t);
    }
    int features(const World&z,int i,int t,float*f,float*h) {
        int idx=Look::features(z,i,t,f,h);
        assert(idx<=CORE_IN+240);fill(f+idx,f+CORE_IN+240,0.f);idx=CORE_IN+240;
        auto add=[&](float v){f[idx++]=v;};
        int hand=z.hand[i],mate=z.hand[1-i],s=z.pose[i],q=z.pose[1-i];
        for(int b=0;b<2;b++){
            int u=z.hand[i^b],k=u==1?0:u==3?1:u==5?2:3;
            for(int a=0;a<4;a++){
                int n=visits[b][a];
                float avg=lagtot[b][a]/float(n+1);
                add(n>0);add(success[b][a]/float(n+1));add(.05f*min(30.f,avg));
                add(.025f*min(50,lagmax[b][a]));add(n?min(90,t-lasttime[b][a])/90.f:1.f);
                add(a==k&&leg[b]>=avg+5.f);
            }
            for(int a=0;a<2;a++){
                add(.16667f*min(6,served[b][a][0]));add(.33333f*min(3,served[b][a][1]));
                add(lastpot[b]==a);add(at[b][a]&&t-at[b][a]<24);
                add(served[b][a][0]>0);add(served[b][a][1]>0);
            }
        }
        for(int a=0;a<4;a++){
            int c=a<ntop?tops[a]:-1;
            for(int b=0;b<2;b++){
                add(min(5,received[b][a])*.2f);add(min(5,deposits[b][a])*.2f);
                add(touched[b][a][0]>0);add(touched[b][a][1]>0);
                add(recent[b][a]&&t-recent[b][a]<23);
                add(c>=0&&gotfrom[b]==c);
            }
            add(c>=0&&shelfdelay[a]>=11);add(c>=0&&shelfdelay[a]>=22&&z.stock[c]!=0);
        }
        for(int a=0;a<2;a++){
            if(a>=n_pots){for(int n=0;n<12;n++)add(0.f);continue;}
            int c=design[a],v=z.stage[a];int filltime[2],platetime[2];
            for(int b=0;b<2;b++) {
                int r=z.pose[i^b],g=z.hand[i^b];auto rt=paths(r);
                auto arrival=[&](int item,int d){
                    int y=(d<0||rt[d].d>=90)?100:rt[d].d+int(paths(rt[d].end)[c].d);
                    for(int e=0;e<length;e++)if(z.stock[e]==item&&rt[e].d<90)y=min(y,rt[e].d+int(paths(rt[e].end)[c].d));
                    return (g==item?int(rt[c].d):y+(g==1?0:5));
                };
                filltime[b]=arrival(3,near25(r,food,nfood));platetime[b]=arrival(5,near25(r,dish,ndish));
                add(clamp((v+1-platetime[b])*.1f,-1.f,1.f));add(platetime[b]<=v+1&&v<=20);
                add(g==5&&v<=20&&leg[b]>20);add(g==3&&v==21&&leg[b]>16);
            }
            add(.087f*clamp(platetime[0]-platetime[1],-12,12));
            add(.087f*clamp(filltime[0]-filltime[1],-12,12));
            add(platetime[0]<platetime[1]&&v<=20);add(filltime[0]<filltime[1]&&v==21);
        }
        for(int a=0;a<4;a++){
            int c=adj[s][a]/4;
            add(c==adj[q][q%4]/4&&c!=s/4);add(c==past[0]);add(c==past[1]);add(edgecount(c)<=2&&c!=s/4);
        }
        assert(idx==NIN-8);
        add((t>=60)&&!served[1][0][0]&&!served[1][1][0]);
        add((t>=90)&&!served[1][0][1]&&!served[1][1][1]);
        add(q/4==adj[s][s%4]/4&&s/4==adj[q][q%4]/4);
        add(mate==hand&&mate!=1);
        return idx;
    }
};
EXEC25(NIN,80,48,18,16,Pace)
using forkmemory=Pace;
#include "resume25.h"
using PlayMem=Pace;
#include "pairplay26.h"
