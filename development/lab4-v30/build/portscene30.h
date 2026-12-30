// Device and native simulator use the same observable state and event-level options.
#ifdef __CUDACC__
#define CF __device__ __forceinline__
#else
#include <cmath>
#include <cstring>
#include <algorithm>
using std::min;using std::max;
#define CF inline
#endif
namespace pier {
constexpr int D=640,NA=16,L=81,T=324,PAD=1680;
using byte=unsigned char;
CF int cell(const int*g,int s){return s/4+g[11+s%4];}
CF int type(const int*g,int c){return g[16+c];}
CF int go(const int*g,int s,int a){return a<4?g[384+s*4+a]:s;}
CF int walk(const int*g,int s,int c,int block=0){return g[PAD+((block*T+s)*L)+c];}
CF int dist(const int*g,int s,int c){return walk(g,s,c)&127;}
CF int end(int link){return link>>10;}
CF int first(int link){return (link>>7)&7;}
CF int after(const int*g,int s,int c,int dest){return dist(g,end(walk(g,s,c)),dest);}
CF float norm(int l){return min(1.5f,l*.082f);}
CF float signedGap(int l){return max(-1.6f,min(1.6f,l*.13f));}
CF int index(int h){return h==9?3:h>>1;}
struct Scene{
    int p[2],h[2],timer[2];
    int role,t;
    byte stock[L];
    int amount[10];
    int last[2],hold[2],still[2],back[2],prior[2],quiet[2],blocked[2];
    int count[2][8],since[2][8],pots[2][4],recent[2][4];
    int dry,stagnant,macro,began,goal,source,choice,lastGoal,lastGoalTime;
    int labels[8],actionLog[8],seen[4],lastChange,place[2];
    int hits,handed,peerChanged;
    int use[7][4],when[7][4],arrival[7],motion[7],visit[7],risk[7];
    CF void init(int own,int other,int turn){
        p[0]=own;p[1]=other;role=turn;h[0]=h[1]=1;timer[0]=timer[1]=23;
        last[0]=last[1]=4;prior[0]=prior[1]=-1;macro=-1;goal=source=lastGoal=-1;
    }
    CF int touches(const int*g,int j){return cell(g,p[j]);}
    CF int active(int l)const{return timer[l]<=20;}
    CF int want(int l)const{return max(0,timer[l]-20);}
    // Event codes: onion pickup, dish pickup, ingredient delivery, scoop, sale, put on counter,
    // pickup from counter, filled pot. 8 means no interaction.
    CF int touch(const int*g,int j){
        int c=touches(g,j),key=type(g,c),&v=h[j];
        int old=v,code=8;
        if(key==1&&v==1){v=3;code=0;}
        else if(key==2&&v==1){v=5;code=1;}
        else if(key==5&&v==9){v=1;code=4;}
        else if(key==3||key==4){
            int k=key-3;
            if(v==3&&timer[k]>20){
                --timer[k];v=1;code=2;pots[j][k]++;
                if(timer[k]==20){count[j][7]++;since[j][7]=t+1;}
            }else if(v==5&&!timer[k]){v=9;timer[k]=23;code=3;pots[j][2+k]++;}
        }else if(key==6){
            if(v!=1&&!stock[c]){stock[c]=byte(v);amount[v]++;v=1;code=5;}
            else if(v==1&&stock[c]){v=stock[c];stock[c]=0;amount[v]--;code=6;}
        }
        if(code<8){
            if(j==0){lastGoal=c;lastGoalTime=t+1;}
            count[j][code]++;since[j][code]=t+1;
            if(code==6&&v!=9){int x=v==3?0:1;count[j][x]++;since[j][x]=t+1;}
            place[j]=c;quiet[j]=0;
            if(key==6 && g[100+c]>0){
                int r=g[100+c]-1;int d=2*j+(code==6);
                use[r][d]++;when[r][d]=t+1;
                arrival[r]=code==6?0:t+1;
            }
            if(j){lastChange=t+1;peerChanged=1;}
            recent[j][3]=recent[j][2];recent[j][2]=recent[j][1];recent[j][1]=recent[j][0];recent[j][0]=code+1;
        }
        return code;
    }
    CF int steer(const int*g,int c){
        if(c<0)return 4;
        int s=p[0],q=p[1],r=walk(g,s,c),a=first(r),d=r&127;
        if(d>=90)return 4;
        if(a==5){
            int v=type(g,c);
            if((v==3||v==4)&&((h[0]==5&&timer[v-3])||(h[0]==3&&timer[v-3]<=20)))return 4;
            return a;
        }
        int me=s/4,other=q/4,w=go(g,s,a)/4,maybe=go(g,q,q%4)/4;
        int conflict=w==other||w==maybe;
        if(!conflict&&!blocked[0])return a;
        int b=walk(g,s,c,other),bd=b&127;
        if(bd<90 && first(b)!=a&&(bd<=d+(w==other?3:1)+2*min(blocked[0],4)||still[1]>=4))return first(b);
        if(w==other&&blocked[0]>=1){
            int alt=4,cost=200;
            for(int j=0;j<4;j++){
                int v=go(g,s,j),f=v/4;
                if(f==me||f==other)continue;
                int x=dist(g,v,c)-2*g[100+f]+3*(f==maybe);
                if(x<cost){cost=x;alt=j;}
            }
            return alt;
        }
        return a;
    }
    CF int aside(const int*g){
        int best=-100,u=4;
        for(int a=0;a<4;a++){
            int v=go(g,p[0],a)/4;
            if(v==p[0]/4||v==p[1]/4)continue;
            int score=4*g[100+v]-5*(v==go(g,p[1],p[1]%4)/4)-2*(v==prior[0])+(t/6+a)%4;
            if(score>best){best=score;u=a;}
        }
        return u;
    }
    CF int action(const int*g){
        if(goal<0||macro==13)return 4;
        int a=first(walk(g,p[0],goal));
        int code=type(g,goal);
        if(a!=5)return a;
        if((code==3||code==4)&&((h[0]==5&&timer[code-3]!=0)||(h[0]==3&&timer[code-3]<=20)))return 4;
        if(code==6&&(stock[goal]!=0)==(h[0]!=1))return role==1&&touches(g,1)==goal?5:4;
        return a;
    }
    CF void tick(const int*g,int my,int mate,int &fed,int &plated,int &sold,int &bump){
        int next[2]={go(g,p[0],my),go(g,p[1],mate)};
        int old[2]={h[0],h[1]};
        bool collision=(next[0]/4==next[1]/4)||(next[0]/4==p[1]/4&&next[1]/4==p[0]/4);
        int a[2]={my,mate};int e[2]={8,8};
        peerChanged=0;quiet[0]++;quiet[1]++;
        for(int j=0;j<2;j++){int r=j^role;if(a[r]==5)e[r]=touch(g,r);}
        fed=(e[0]==2)+(e[1]==2);plated=(e[0]==3)+(e[1]==3);sold=(e[0]==4)+(e[1]==4);
        dry=(fed||plated||sold)?0:dry+1;
        bump=0;
        for(int j=0;j<2;j++){
            int q=p[j],x=q/4;
            bool jam=collision&&next[j]/4!=x;
            bump+=jam;
            int v=p[j]=collision?x*4+next[j]%4:next[j];
            blocked[j]=jam?blocked[j]+1:0;
            if(j==0)hits+=jam;
            else if(e[j]==6)handed++;
            if(x!=v/4){if(prior[j]==v/4)back[j]++;prior[j]=x;still[j]=0;}else still[j]++;
            if(old[j]!=h[j])hold[j]=0;else hold[j]++;
            if(j==0){stagnant=q==v&&h[0]==old[0]?stagnant+1:0;}
            else{
                int r=e[j]!=8?5:(q==v?4:v%4+(x==v/4?6:0));
                for(int k=7;k>0;k--)actionLog[k]=actionLog[k-1];
                actionLog[0]=1+r;
            }
            last[j]=a[j];
            if(timer[j]>0&&timer[j]<=20)timer[j]--;
        }
        for(int j=0;j<g[348];j++){
            int c=g[349+j];int d=dist(g,p[1],c);
            int old=risk[j];
            if(old>0)motion[j]=max(-9,min(9,motion[j]-(motion[j]>0)+(motion[j]<0)+3*((old>d)-(old<d))));
            risk[j]=d;visit[j]+=d<=2;
        }
        ++t;
        if(e[0]!=8||e[1]!=8||blocked[0]||my>=4||t-began>=6||macro==13)macro=-1;
    }
};
}
