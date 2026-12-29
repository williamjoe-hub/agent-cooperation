// Offline only. Uses the public-board simulator and frozen teammate estimators
// shipped with the earlier public corridor experiment.
#include "../../../../lab4-v24/multi/repro/peer24.h"
#include "../../../../lab4-v24/multi/repro/motion20.h"
#include <iomanip>
#include <limits>
#include <sstream>
namespace flow {
constexpr int M=6;
Peer bydistance[M];
int freeface[MAXS], compressed[MAXS];
int family,model;
bool normalize;
void init(const string &name, int fam,int which,int role){
    family=fam;model=which;ownRole=role;
    normalize=(fam==0);
    ifstream f(name+".text"); assert(f.good());
    auto old=cin.rdbuf(f.rdbuf());int maps;cin>>maps; assert(maps==1);
    clearBoard();prepare();cin>>peers;assert(peers==M);
    for(int i=0;i<M;i++)bank[i].load(cin);
    for(int i=0;i<M;i++)bydistance[i].load(cin),bydistance[i].useDistance=true;
    cin.rdbuf(old);
    ifstream g(name+".bin",ios::binary);g.read((char*)actors,sizeof(actors));assert(g.good());
    vector<Record>().swap(tab);vector<Visit>().swap(seen);
    assert(W==9&&H==7&&pots.size()==2&&pots[0]==6&&pots[1]==32);
    for(int c:floor_){
        int v=-1;
        for(int j=4*c;j<4*(c+1);j++)if(board[mate[j]]==1&&v<0)v=j;
        for(int j=4*c;j<4*(c+1);j++)freeface[j]=v,compressed[j]=board[mate[j]]==1?v:j;
    }
}
inline bool shelf(int c){return c==12||c==21||c==30||c==39||c==14||c==23||c==41;}
inline int item(uint32_t box,int c){
    while(box){int x=box&255;if((x&63)==c)return x&128?5:x&64?9:3;box>>=8;}return 1;
}
inline void put(uint32_t &box,int c,int h){
    uint32_t out=0;int offset=0;
    while(box){
        int x=box&255;
        if(h!=1&&c<(x&63)){
            out|=uint32_t(c+(h==5)*128+(h==9)*64)<<offset;
            h=1;offset+=8;
        }
        if((x&63)!=c){out|=uint32_t(x)<<offset;offset+=8;}
        box>>=8;
    }
    if(h!=1)out|=uint32_t(c+(h==5)*128+(h==9)*64)<<offset;
    box=out;
}
inline int transfer(State&z,int i){
    int c=mate[z.s[i]];auto &h=z.h[i];
    if(board[c]!=2)return interact(z,i);
    int obj=item(z.items,c);
    if(h==1&&obj!=1){put(z.items,c,1);h=obj;}
    else if(h!=1&&obj==1&&z.items<0x1000000U){put(z.items,c,h);h=1;}
    return 0;
}
inline int advance(State&z,int a,int b){
    int x=nxt[z.s[0]][a],y=nxt[z.s[1]][b];
    if(x/4==y/4||(x/4==z.s[1]/4&&y/4==z.s[0]/4)){
        x=z.s[0]/4*4+x%4;y=z.s[1]/4*4+y%4;
    }
    int sales=0;
    if(b==5&&ownRole)sales+=transfer(z,1);
    if(a==5)sales+=transfer(z,0);
    if(b==5&&!ownRole)sales+=transfer(z,1);
    z.s[0]=x;z.s[1]=y;
    for(int i=0;i<2;i++)if(z.p[i]&&z.p[i]<=20)z.p[i]--;
    return sales;
}
inline int basic(const State&z,int which){
    int s=z.s[1],h=z.h[1],best=9999,choice=999,a=-1;
    auto add=[&](int x,int bonus){
        Entry e=gcost[s][x];int d=e.distance+bonus;
        if(d<best||(d==best&&x<choice)){best=d;choice=x;a=e.action;}
    };
    bool need=max(z.p[0],z.p[1])>20,cooking=min(z.p[0],z.p[1])<=20;
    if(h==9)add(17,0);
    if(h==3||h==5){
        for(int j=0;j<2;j++){
            int t=z.p[j];
            if(h==3&&t>20)add(pots[j],0);
            if(h==5&&t<=20)add(pots[j],t*(which==2?1:2));
        }
        if((h==3?!need:!cooking))for(int c:counters)if(item(z.items,c)==1)add(c,0);
    }
    if(h==1){
        bool pl=cooking&&z.h[0]!=5;
        for(uint32_t it=z.items;it;it>>=8){
            int c=it&63;
            if(it&128){if(pl)add(c,which==1?-80:-40);}
            else if(it&64)add(c,which==1?-200:-120);
            else if(need)add(c,0);
        }
        if(pl)add(61,which==1?-70:-30);
        if(need)add(9,10);
    }
    if(a>=0&&a<4&&nxt[s][a]/4==z.s[0]/4)return -2;
    return a;
}
inline void probabilities(const State&z,int which,float*p,int time=100){
    if(family==4){
        int b=basic(z,which);
        float eps=which==0?.05f:which==1?.035f:.025f;
        if(b<0)eps+=(1-eps)*(b==-1?.15f:which==2?.10f:.25f);
        for(int j=0;j<5;j++)p[j]=eps*.2f;
        p[b<0?4:b]+=1.f-eps;
    }else if(family==2){
        actors[which].sample(z,1-ownRole,p);
    }else{
        Peer &r=(family==0?bank:bydistance)[which];
        r.sample(z,time,r.tmp,0,p);
        for(int a=0;a<6;a++)p[a]=(1.f-r.noise)*p[a]+(a<5?.2f*r.noise:0);
    }
}
inline void mix(const State&z,float*p){
    if(model>=0){probabilities(z,model,p);return;}
    int mask=-model;
    int count=0;
    for(int m=0;m<(family==4?3:M);m++)if(mask&(1<<m)){
        float y[6]={};probabilities(z,m,y);
        for(int a=0;a<6;a++)p[a]+=y[a];count++;
    }
    for(int a=0;a<6;a++)p[a]/=count;
}
inline bool legal(const State&z,int c,bool turn){
    int h=z.h[0];
    if(board[c]!=2)return valid(z,0,c,turn);
    int x=item(z.items,c);
    if(h==1)return x!=1;
    if(x!=1||z.items>=0x1000000U)return false;
    if(h==3)return shelf(c)||max(z.p[0],z.p[1])<=20;
    if(h==5)return min(z.p[0],z.p[1])>20||z.h[1]==5||(family==4&&shelf(c));
    if(h==9)return family==4&&(c==14||c==23||c==41);
    return false;
}
inline int options(const State&z,int*a){
    int s=z.s[0],n=0;
    if(legal(z,mate[s],false)){a[n++]=5;if(z.h[0]==9&&mate[s]==17)return n;}
    for(int j=0;j<4;j++){
        int t=nxt[s][j];
        if(t/4!=s/4||(t!=s&&legal(z,mate[t],true)))a[n++]=j;
    }
    a[n++]=4;return n;
}
inline int category(int h){return h==9?3:h>>1;}
inline int from_category(int h){return h==3?9:2*h+1;}
inline U encode(State z){
    int x=z.s[0];int c=mate[x];
    bool reserve=board[c]==2&&shelf(c)&&(z.h[0]!=1||z.h[1]!=1);
    if(!reserve&&!legal(z,c,true)&&!(z.h[0]==5&&board[c]==8))z.s[0]=freeface[x];
    if(normalize)z.s[1]=compressed[z.s[1]];
    // For movement, all facings that predict the same teammate step are equivalent.
    // Keep the exact facing on interactions and when the leading path is blocked.
    if(family==4){
        int style=model==-1?0:model==-2?1:model==-4?2:0;
        int a=basic(z,style);
        int b=model==-7?basic(z,1):a,d=model==-7?basic(z,2):a;
        if(0<=a&&a<4){
            int s=z.s[1];
            for(int j=4*(s/4);j<=s;j++){
                z.s[1]=uint16_t(j);
                if(basic(z,style)==a && (model!=-7 || (basic(z,1)==b && basic(z,2)==d)))break;
            }
        }
    }
    return (U(z.items)<<30)|(U(z.s[0])<<22)|(U(z.s[1])<<14)|
           (U(category(z.h[0]))<<12)|(U(category(z.h[1]))<<10)|(z.p[0]<<5)|z.p[1];
}
inline State decode(U key){
    State z{};z.items=key>>30;
    z.s[0]=(key>>22)&255;z.s[1]=(key>>14)&255;
    z.h[0]=from_category((key>>12)&3);z.h[1]=from_category((key>>10)&3);
    z.p[0]=(key>>5)&31;z.p[1]=key&31;return z;
}
inline float potential(const State&z){
    int busy=0,need=0,ready=20,food=0,plates=0;float val=0;
    for(int p:z.p){
        if(p>20)val+=(23-p)*.208f,need+=p-20;
        else val+=.632f+.0052f*(20-p),busy++,ready=min(ready,p);
    }
    int toO[2]={nearO[z.s[0]],nearO[z.s[1]]};
    for(uint32_t it=z.items;it;it>>=8){
        int c=it&63;
        if(it&128){plates++;val+=.033f;}
        else if(it&64)val+=.89f;
        else{
            food++;val+=.138f-min(10,gap[c])*.008f;
            for(int i=0;i<2;i++)toO[i]=min(toO[i],reach[c][z.s[i]]);
        }
    }
    for(int i=0;i<2;i++){
        int s=z.s[i],h=z.h[i];
        if(h==9){val+=1.f-.013f*nearX[s];continue;}
        if(h==1){val-=.010f*min(toO[i],busy&&plates<busy?nearB[s]+ready/6:25);continue;}
        int d=20;
        for(int j=0;j<2;j++){
            int t=z.p[j],r=reach[pots[j]][s];
            if(h==3&&t>20)d=min(d,r);
            if(h==5&&t<=20)d=min(d,max(t+1,r));
        }
        if(h==3){food++;val+=.195f-.011f*min(d,12);}
        else{plates++;val+=.143f-.0065f*d;}
    }
    val-=.032f*max(0,food-need-1)+.125f*max(0,plates-busy);
    return val;
}
}
