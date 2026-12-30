#include "partner.h"
int passMode=0;
PUBLIC void set30(int v){passMode=v;}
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

        // A previous bump plus the teammate's new heading identifies a contested vertex.
        // The space is still empty, so blocking only the occupied square cannot make progress.
        const int mode=passMode;
        bool contested=w==maybe&&w!=other&&w!=me;
        bool intent=maybe==me;
        bool crossing=contested&&(blocked[0]||((mode&2)&&still[1]<1)||((mode&4)&&still[1]<3));
        if(mode&&crossing){
            if(mode&1){
                int avoid=walk(g,s,c,maybe),move=first(avoid),to=go(g,s,move)/4;
                if((avoid&127)<=d+((mode&8)?2:0)&&to!=other&&to!=maybe&&to!=me)return move;
            }
            if(!(mode&16)||blocked[0])return 4;
        }
        if(mode&&w==other&&intent&&((mode&4)||blocked[0]||((mode&2)&&!still[1]))){
            int route=walk(g,s,c,other);
            if((route&127)<=d+((mode&8)?5:3)&&first(route)!=a)return first(route);
            int alt=4,cost=200;
            for(int j=0;j<4;j++){
                int v=go(g,s,j),f=v/4;
                if(f==me||f==other)continue;
                int degree=g[100+f];
                int x=dist(g,v,c)-3*degree+int(f==prior[0])+(degree<=1?4:0);
                if(x<cost){cost=x;alt=j;}
            }
            if(alt!=4)return alt;
        }
        if((mode&32)&&w==other&&maybe!=me&&maybe!=other&&!still[1]&&!blocked[0]){
            // A moving teammate is very likely to vacate its current cell.
            return a;
        }
        if((mode&64)&&w==other&&maybe!=me&&still[1]<=1&&blocked[0]==0){
            int route=walk(g,s,c,other);
            if((route&127)<=d+1)return first(route);
            return a;
        }
        if((mode&128)&&w==other&&still[1]>=4){
            int route=walk(g,s,c,other);
            if((route&127)<90)return first(route);
        }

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
    CF int action(const int*g){return macro==13?4:macro==14?aside(g):steer(g,goal);}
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
        ++t;
        if(e[0]!=8||e[1]!=8||bump||my>=4||t-began>=8||macro==14)macro=-1;
    }
    CF void observe(const int*g,float*x,float*logit,int*dest){
        // Time and inventories.
        for(int j=0;j<D;j++)x[j]=0;
        for(int j=0;j<NA;j++){logit[j]=-80.f;dest[j]=-1;}
        int need=want(0)+want(1),busy=active(0)+active(1),low=min(timer[0],timer[1]);
        int s=p[0],q=p[1],u=h[0],v=h[1],eta=400-t;
        x[0]=t*.0025f;x[1]=min(1.f,eta*.018f);
        x[2]=eta<=80;x[3]=eta<=46;x[4]=eta<=33;x[5]=eta<=24;x[6]=eta<=12;
        x[7]=t<30;x[8]=need/6.f;x[9]=busy*.5f;x[10]=need==1;x[11]=need==0;
        x[12]=amount[3]*.33f;x[13]=amount[5]*.5f;x[14]=amount[9];x[15]=min(1.f,dry*.034f);
        for(int m=0;m<2;m++){
            int c=g[3+m],n=timer[m],d=dist(g,s,c),r=dist(g,q,c);
            float *f=x+16+32*m;
            f[0]=n==23;f[1]=n==22;f[2]=n==21;f[3]=n==0;f[4]=n<=20;f[5]=n<=12;f[6]=n<=7;f[7]=n<=3;
            f[8]=min(20,n)*.05f;f[9]=norm(d);f[10]=norm(r);f[11]=signedGap(d-r);
            f[12]=r<d;f[13]=d==1;f[14]=r==1;f[15]=v==3&&n==21;
            int myfood=dist(g,s,g[1])+after(g,s,g[1],c),matefood=dist(g,q,g[1])+after(g,q,g[1],c);
            int mydish=dist(g,s,g[2])+after(g,s,g[2],c),matedish=dist(g,q,g[2])+after(g,q,g[2],c);
            int goal=after(g,s,c,g[5]);
            f[16]=norm(myfood);f[17]=norm(matefood);f[18]=norm(mydish);f[19]=norm(matedish);
            f[20]=signedGap((u==3?d:myfood)-(v==3?r:matefood));
            f[21]=signedGap((u==5?d:mydish)-(v==5?r:matedish));
            f[22]=norm(goal);f[23]=norm(after(g,s,c,g[1]));f[24]=norm(after(g,s,c,g[2]));
            f[25]=signedGap(n+1-(u==5?d:mydish));f[26]=signedGap(n+1-(v==5?r:matedish));
            f[27]=signedGap(eta-goal-max(n+1,(u==5?d:mydish)));
            f[28]=min(1.f,pots[0][m]*23.f/(t+25));f[29]=min(1.f,pots[1][m]*23.f/(t+25));
            f[30]=min(1.f,pots[0][m+2]*51.f/(t+25));f[31]=min(1.f,pots[1][m+2]*51.f/(t+25));
        }
        for(int r=0;r<2;r++){
            float *f=x+80+r*56;
            int pose=p[r];f[index(h[r])]=1;
            f[4+pose%4]=1;
            f[8]=min(1.f,still[r]*.125f);f[9]=min(1.f,hold[r]*.05f);f[10]=min(1.f,blocked[r]*.33f);f[11]=min(1.f,quiet[r]*.033f);
            f[12]=min(1.f,back[r]*11.f/(t+10));f[13]=g[100+pose/4]*.25f;
            f[14]=pose/4%g[0]*.125f;f[15]=pose/4/g[0]*.125f;
            for(int j=0;j<8;j++){
                f[16+j]=min(1.f,count[r][j]*.25f);
                f[24+j]=min(1.5f,count[r][j]*((j==0||j==2||j==5)?16.f:43.f)/(t+18));
                f[32+j]=since[r][j]?min(1.f,(t-since[r][j])*.025f):1.28f;
            }
            for(int j=0;j<2;j++)if(recent[r][j])f[40+j*8+recent[r][j]-1]=1;
        }
        for(int j=0;j<6;j++)if(actionLog[j])x[192+j*10+actionLog[j]-1]=1;
        x[252]=min(1.f,stagnant*.2f);x[253]=min(1.f,hits*9.f/(t+8));x[254]=min(1.f,handed*.22f);x[255]=min(1.f,(t-lastGoalTime)*.04f);
        for(int j=0;j<5;j++)dest[j]=g[j+1];
        for(int j=0;j<4;j++)dest[5+j]=g[6+j];
        int score[NA];for(int j=0;j<NA;j++)score[j]=9999;
        for(int y=0;y<g[10];y++){
            if(type(g,y)!=6||g[100+y]==0)continue;
            bool exist=false;
            for(int j=5;j<9;j++)exist|=y==dest[j];
            if(exist)continue;
            int d=dist(g,s,y);if(d>=90)continue;
            int item=stock[y];
            if(!item){
                if(u!=3&&u!=5)continue;
                int m=3*d+min(after(g,s,y,g[1]),after(g,s,y,g[2]));
                if(m<score[12]){score[12]=m;dest[12]=y;}
                int w=3*d+min(16,dist(g,q,y))+g[184+y]+(g[100+y]<2?7:0);
                if(w<score[15]){score[15]=w;dest[15]=y;}
            }else{
                int a=item==3?9:item==5?10:11;
                int gap=item==9?after(g,s,y,g[5]):min(after(g,s,y,g[3]),after(g,s,y,g[4]));
                int m=2*d+gap;
                if(m<score[a]){score[a]=m;dest[a]=y;}
            }
        }
        if(dest[15]==dest[12])dest[15]=-1;
        for(int j=0;j<NA;j++){
            int c=dest[j];if(c<0)continue;
            int route=walk(g,s,c),d=route&127,other=dist(g,q,c),a=first(route),e=end(route);
            if(d>=90)continue;
            int pot=j==2||j==3?timer[j-2]:99;
            int item=stock[c];
            int next=go(g,s,a)/4,ob=go(g,q,q%4)/4;
            bool hit=next==q/4,threat=next==ob;
            float *f=x+256+24*j;
            int da=dist(g,e,g[3]),db=dist(g,e,g[4]),food=dist(g,e,g[1]),dish=dist(g,e,g[2]),service=dist(g,e,g[5]);
            f[0]=1;f[1]=norm(d);f[2]=norm(other);f[3]=signedGap(d-other);
            f[4]=d==1;f[5]=other==1;f[6]=hit;f[7]=threat;
            f[8]=item==3;f[9]=item==5;f[10]=item==9;f[11]=g[100+c]*.25f;
            f[12]=norm(da);f[13]=norm(db);f[14]=norm(food);f[15]=norm(dish);f[16]=norm(service);
            f[17]=signedGap(dist(g,s,g[1])-d-food);f[18]=signedGap(dist(g,s,g[2])-d-dish);
            f[19]=norm(g[184+c]);f[20]=norm(g[265+c]);f[21]=c==lastGoal;
            f[22]=signedGap(eta-d-service);f[23]=g[100+c]>=2;
            float hint=-80;
            if(j==0&&u==1)hint=2.65f-.214f*d-(need?0.f:3.f)-(need==1&&v==3?1.45f:0.f);
            if(j==1&&u==1)hint=(low<=13?3.05f:busy?2.33f:-1.38f)-.165f*d-2.2f*(v==5);
            if(j==2||j==3){
                if(u==3&&pot>20)hint=4.7f-(pot-21)*.92f-.26f*d;
                if(u==5&&pot<=20)hint=4.7f-.23f*max(d,pot+1);
                if(u==3&&pot<=20&&pot<14&&(v==5||v==1||v==9))hint=.38f-.12f*max(d,pot+1);
                if(u==5&&pot==21&&v==3)hint=.12f-.13f*d;
            }
            if(j==4&&u==9)hint=6.f;
            if(j>=5&&u!=9){
                bool spare=(u==3)?(!need||(need==1&&v==3)):(!busy||(busy==1&&v==5));
                if(u!=1&&!item)hint=(spare?2.1f:(g[100+c]>1?-1.18f:-2.5f))-.31f*d;
                if(u==1&&item)hint=(item==9?6.f:item==5?(busy&&v!=5?3.5f:-1.f):need?2.8f:-1.3f)-.31f*d;
            }
            if(hint>-40.f){hint-=.53f*hit+.16f*threat;logit[j]=hint;}
        }
        bool near=blocked[0]||stagnant>1;
        for(int a=0;a<4;a++)near|=go(g,s,a)/4==q/4;
        logit[13]=u==5&&low<6?.23f:-2.4f;
        logit[14]=near?-.82f:-5.25f;
    }
};
} // namespace pier


using namespace pier;
using Model30=Policy25<640,128,64,31>;
PUBLIC void setup25(){chart24();}
PUBLIC int build_routes(int*g){
    std::fill(g+PAD,g+PAD+L*T*L,90+(4<<7));
    for(int block=0;block<L;block++){
        if(block&&g[16+block]!=7)continue;
        for(int s=0;s<T;s++){
            if(g[16+s/4]!=7||s/4==block)continue;
            int *out=g+PAD+(block*T+s)*L;
            int q[T],d[T]={},f[T];
            q[0]=s;d[s]=1;f[s]=5;int len=1;
            for(int j=0;j<len;j++){
                int u=q[j],c=cell(g,u);
                if(c<0||c>=L)return -1;
                if(g[16+c]!=7&&(out[c]&127)==90)out[c]=d[u]+(f[u]<<7)+(u<<10);
                for(int a=0;a<4;a++){
                    int v=go(g,u,a);
                    if(v/4==block||d[v])continue;
                    d[v]=d[u]+1;f[v]=j?f[u]:a;q[len++]=v;
                }
            }
        }
    }
    return sizeof(Scene);
}
PUBLIC int local30(const int*g,int size,const int*poses,const int*action,float*x,float*prior,int*target,int*out){
    for(int b=0;b<size;b++){
        Scene z{};z.init(poses[3*b],poses[3*b+1],poses[3*b+2]);
        for(int t=0;t<400;t++){
            int n=b*400+t;
            int *cells=target+16*n;
            z.observe(g,x+640*n,prior+16*n,cells);
            for(int j=0;j<16;j++){z.macro=j;z.goal=cells[j];out[n*16+j]=z.action(g);}
            int u,v,r,h;z.tick(g,action[2*n],action[2*n+1],u,v,r,h);
        }
    }
    return 0;
}
PUBLIC int replay30(const int*g,int size,const int16_t*meta,const float *draws,const int16_t*trace,
    const Model30*fn,int16_t*res,int start,int mix,int16_t*view){
    n=1;int norm0=0;
    for(int b=0;b<size;b++){
        int i=meta[3*b],j=i^1,k=meta[3*b+1],cut=start<0?meta[3*b+2]:start;
        const int16_t *log=trace+24*400*b;int poses[2];poses[i]=log[0];poses[j]=log[1];
        reset24(poses);Scene z{};z.init(poses[i],poses[j],i);
        int count=0,miss=0,jams=0,gap=0,choices=0,hits=0;
        for(int t=0;t<400;t++){
            World &w=all[0];auto f=log+24*t;
            if(z.p[0]!=w.pose[i]||z.p[1]!=w.pose[j]||z.h[0]!=w.hand[i]||z.h[1]!=w.hand[j]||
                   z.timer[0]!=w.stage[pot[g[3]]]||z.timer[1]!=w.stage[pot[g[4]]]||memcmp(w.stock,z.stock,length)!=0)return -1000-t;
            if(t<=cut&&(z.p[0]!=f[0]||z.p[1]!=f[1]||z.h[0]!=f[2]||z.h[1]!=f[3]||z.timer[0]!=f[4+pot[g[3]]]||z.timer[1]!=f[4+pot[g[4]]]))return -t-1;
            int a=f[6],r=peers[k].sample(w,t,1.f,j,draws[400*b+t]);
            if(t<cut){miss+=r!=f[7];r=f[7];}
            else{
                if(z.macro<0){
                    float x[640],h[31];int cells[16];z.observe(g,x,h,cells);fill(h+16,h+31,-1.e4f);
                    int best=fn->choose(x,h,0,true);
                    if(mix&&((z.stagnant>=3&&z.stagnant%4==3)||(z.dry>=29&&z.dry%5==0))){
                        h[best]=-100.f;int alt=fn->choose(x,h,0,true);
                        if(h[alt]>-40.f)best=alt;
                    }
                    z.macro=best;z.goal=cells[best];z.began=t;choices++;
                }
                a=z.action(g);
            }
            if(view){auto y=view+(400*b+t)*5;y[0]=a;y[1]=r;y[2]=z.macro;y[3]=z.goal;y[4]=count;}
            int fed,plated,sold,hit;z.tick(g,a,r,fed,plated,sold,hit);
            B raw[2][NF],u[2];u[i]=a;u[j]=r;move24(u,raw[0]);
            count+=sold;jams+=hit;gap=max(gap,z.dry);hits+=z.dry>28;
        }
        auto u=res+6*b;u[0]=count;u[1]=jams;u[2]=gap;u[3]=choices;u[4]=hits;u[5]=miss;norm0+=miss;
    }
    return norm0;
}
