// Actor with primitive actions, counter transfers, face-aware directional costs
// and dynamic detours around the other cook.
#include "skills26.h"
constexpr int NIN=448,NA=6;
struct Vigil: Canto{
    int ages[2]={}, older[2]={-1,-1}, clogs=0,alternations[2]={},recent[2]={-1,-1};
    void note(const World&x,const World&z,int i,int a,int t){
        Canto::note(x,z,i,a,t);
        for(int b=0;b<2;b++){
            int j=i^b;
            bool back=z.pose[j]/4==older[b]&&z.pose[j]/4!=x.pose[j]/4;
            alternations[b]=back?min(16,alternations[b]+2):max(0,alternations[b]-1);
            older[b]=x.pose[j]/4;
            if(z.hand[j]!=x.hand[j]){
                ages[b]=0;
                recent[b]=x.pose[j]/4+offset[x.pose[j]%4];
            }else ++ages[b];
        }
        clogs=x.pose[i]/4==z.pose[i]/4&&x.pose[1-i]/4==z.pose[1-i]/4?clogs+1:0;
    }
    int features(const World&z,int i,int t,float*f,float*h){
        float bias[COptions];
        int d=Canto::features(z,i,t,f,bias);
        if(d>336)return -1;
        fill(f+d,f+336,0.f);
        int used=336;auto put=[&](float x){f[used++]=x;};
        int s=z.pose[i],q=z.pose[i^1],hand=z.hand[i],mate=z.hand[i^1];
        int near=s/4,other=q/4;
        int ahead=adj[q][q%4]/4;
        auto p=paths(s);auto r=paths(s,other);auto o=paths(q);
        int need=0,l=23,high=0,taken=0;
        for(int u=0;u<n_pots;u++){
            int v=z.stage[u];l=min(l,v);high=max(high,v);need+=max(v-20,0);
        }
        for(int c=0;c<length;c++)taken+=!!z.stock[c];
        float votes[6][7]; 
        for(auto &v:votes)fill(v,v+7,-5.f);
        auto rec=[&](int a,int group,float v){votes[a][group]=max(votes[a][group],v);};
        for(int a=0;a<12;a++){
            int c=target[a];
            if(c<0||bias[a]<-40)continue;
            int u=p[c].first,v=r[c].first,dist=p[c].d,det=r[c].d;
            float w=bias[a];
            int group=a<2?0:a<3?1:a<5?2:a<6?3:hand==1?4:5;
            bool hit=adj[s][u]/4==other;
            if(a>=3&&a<5&&u==5&&hand==5&&z.stage[a-3])u=4;
            rec(u,group,w-(hit?1.15f:0.f));
            if(det<90&&u!=v&&hit&&det<=dist+6&&v!=5)rec(v,group,w-.38f*(det-dist)+.22f);
            if(u<4&&!hit&&v!=u&&det==dist)rec(v,group,w-.15f);
            if(u<4&&adj[s][u]/4==ahead&&v!=u&&det-dist<=4)rec(v,group,w-.3f*(det-dist));
        }
        int targetCell=near+offset[s%4];
        bool hot=board[targetCell]==8&&hand==5&&z.stage[pot[targetCell]]<=20&&z.stage[pot[targetCell]]>0;
        bool jam=memo.blocked||memo.jam||tail>=4||empty>24;
        for(int a=0;a<6;a++){
            int next=adj[s][a],pos=next/4,c=pos+offset[next%4],g=z.stock[c];
            bool turn=near==pos&&a<4;
            bool hop=pos==other;
            bool bump=pos==ahead&&near!=pos;
            bool use=(board[c]==4||board[c]==6)?hand==1:
                board[c]==8?((hand==3&&z.stage[pot[c]]>20)||(hand==5&&z.stage[pot[c]]<=20)):
                board[c]==7?hand==9:
                board[c]==2?((g>0)==(hand==1)):false;
            bool cross=board[c]==2&&(edgecount(c)>=2);
            if((a==5||turn)&&use&&board[c]==2){
                float rv=(hand==1?(g==9?4.8f:(g==3?need>0:l<=20)?2.2f:-2.9f):
                         (hand==3?need==0:hand==5?l>20:false)?2.2f:cross?-1.8f:-3.1f);
                if(hand==9)rv=-3.7f;
                rec(a,6,rv-(turn?.55f:0.f));
            }
            float raw=*max_element(votes[a],votes[a]+7);
            float h0=raw>-4.95f?raw*.96f:(jam?-2.85f:-4.15f);
            if(a==4)h0=max(h0,hot?3.5f:(jam?-2.55f:-3.15f));
            if(a<4){
                if(turn&&(!use||next==s))h0=-80.f;
                if(hop)h0-=.58f+(memo.blocked>0?.65f:0.f);
                if(bump)h0-=.36f;
                if(pos==older[0]&&alternations[0]>=3&&pos!=near)h0-=.75f;
                if(turn&&use&&board[c]==8&&hand==5&&z.stage[pot[c]]>10)h0-=.56f;
            }else if(a==5&&(!use||hot))h0=-80.f;
            h[a]=h0;
            for(int b=0;b<7;b++)put(votes[a][b]*.2f);
            put(use);put(hop);put(bump);put(cross);put(pos==older[0]);put(pos==older[1]);
            put(a==5||turn);put(c==recent[0]);put(c==recent[1]);put(h0>-40.f?h0*.18f:-1.5f);
        }
        put(min(10,clogs)*.1f);put(alternations[0]*.08f);put(alternations[1]*.08f);
        put(mate==3&&need==1);put(mate==5&&l<=20);put(hot);put(jam);put(min(taken,5)*.2f);put(min(60,empty)/60.f);put(near==ahead);
        return used;
    }
    int action(const World&z,int i,int t,int opt,int span){return opt;}
    bool interrupt(const World&x,const World&z,int i,int a,int span,int option){return true;}
};
EXEC25(NIN,80,48,NA,16,Vigil)
PUBLIC int observe26(int rows,const int16_t*info,const int16_t*trace,float*obs,float*hints){
    int used=0;n=1;
    for(int b=0;b<rows;b++){
        int i=info[3*b];auto src=trace+24*400*b;
        int v[2];v[i]=src[0];v[1-i]=src[1];
        reset24(v);
        Vigil m;m.initialize(all[0],i);
        for(int t=0;t<400;t++){
            auto f=src+24*t;World z=all[0];
            if(z.pose[i]!=f[0]||z.pose[1-i]!=f[1]||z.hand[i]!=f[2]||z.hand[1-i]!=f[3]||z.stage[0]!=f[4])return -t-1;
            auto o=obs+used*NIN;
            int d=m.features(z,i,t,o,hints+used*NA);if(d>NIN||d<0)return -2010;
            fill(o+d,o+NIN,0.f);used++;
            B acts[2],raw[2][NF];acts[i]=f[6];acts[1-i]=f[7];
            move24(acts,raw[0]);m.note(z,all[0],i,f[6],t+1);
        }
    }
    return used;
}
