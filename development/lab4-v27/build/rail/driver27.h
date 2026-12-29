// Offline model-based dynamic programming against stochastic observable behaviors.
// Only actions keyed by map geometry and observable state are exported.
#define REACTION_LIB
#include "counter24.cpp"
#include <chrono>
#include <iomanip>
#include <cassert>
#include <numeric>
#include <utility>
#include <bitset>
using namespace std;
using Clock=chrono::steady_clock;
auto begun=Clock::now();
double elapsed(){return chrono::duration<double>(Clock::now()-begun).count();}
struct Input{U id;int step,role;};
struct Vertex{State z;float p[6];float v;int hits=0,count=0,best=-1;};
struct Edge{int child[6];float r;};
struct List{int lo; unsigned mask;};
struct Export{U code;int action,n;};
static int sideFilter=0,variant26=0;
static int budget,modeRule,maxItems,extendFlags;
static float rewardRate,discount,discountMiss;
int canonical[MAXS];
vector<Vertex> bank;
vector<int> slot,start,origin,age;
vector<int> baselineTraj;
int mask;
inline State decodeState(U key){
    State z{};z.items=key>>34;z.s[0]=(key>>25)&511;z.s[1]=(key>>16)&511;
    z.h[0]=((key>>13)&7)*2+1;z.h[1]=((key>>10)&7)*2+1;
    z.p[0]=(key>>5)&31;z.p[1]=key&31;
    return z;
}
inline U key(const State &z){
    State y=z;y.s[0]=canonical[z.s[0]];
    return code(y);
}
inline int locate(U val){
    int i=hash64(val)&mask;
    while(slot[i]&&key(bank[slot[i]].z)!=val)i=(i+1)&mask;
    return i;
}
inline int findId(const State &z){return z.items>=16777216?0:slot[locate(key(z))];}
inline int draw(const float*p,float u){
    for(int b=0;b<5;b++){if(u<p[b])return b;u-=p[b];}return 5;
}
void forecast(const State &z,float*p){
    for(int b=0;b<6;b++)p[b]=0;
    for(int k=0;k<3;k++){
        float w=(modeRule<3)?(k==modeRule):modeRule==3?1.f/3:modeRule==4?(k==1?0:.5f):modeRule==5?(k==2?0:.5f):modeRule==6?(k==0?0:.5f):(.16f+.52f*(k==modeRule-7));
        if(!w)continue;
        style=k;int b=intent(z);
        float s=(k==0?.05f:k==1?.035f:.025f);
        if(b<0)s+=(1-s)*(b==-1?.15f:k==2?.10f:.25f);
        for(int a=0;a<5;a++)p[a]+=.20f*s*w;
        p[b<0?4:b]+=(1-s)*w;
    }
}
inline int addState(State z){
    if(z.items>=16777216)return 0;
    U val=key(z);
    int k=locate(val);
    if(slot[k])return slot[k];
    int id=bank.size(); if(id>budget)return 0;
    slot[k]=id;
    Vertex v{};v.z=z;v.v=evaluate(z);forecast(z,v.p);bank.push_back(v);
    return id;
}
inline unsigned legal(const State& z){
    int s=z.s[0],h=z.h[0],q=z.s[1],g=z.h[1];
    bool need=z.p[0]>20||(np>1&&z.p[1]>20),cook=z.p[0]<=20||(np>1&&z.p[1]<=20);
    unsigned todo=16;
    auto touch=[&](int c,bool turn){
        if(board[c]!=2){
            if((extendFlags&8)&&board[c]==8&&h==3&&z.p[potAt(c)]==0&&g==5&&ownRole==1)return true;
            return valid(z,0,c,turn);
        }
        if(get(z.items,c)!=1)return h==1;
        if(h==1)return (ownRole||turn)&&mate[q]==c&&g!=1;
        if(z.items>>(8*maxItems))return false;
        if(variant26==1&&W==9&&H==5&&c!=11&&c!=15&&c!=18&&c!=27&&c!=38&&c!=42)return false;
        if(variant26==2&&W==9&&H==5&&c!=11&&c!=15)return false;
        if(variant26==3&&W==8&&H==5&&(c<18||c>21))return false;
        if(variant26==4&&W==7&&H==7&&(c%W<2||c%W>4))return false;
        if(relay)return find(bridges.begin(),bridges.end(),c)!=bridges.end() && (h!=9||extendFlags&4);
        if(h==3)return useful[c]||!need||nearP[s]<=4||extendFlags&1;
        if(h==5)return !cook||z.h[1]==5||extendFlags&2;
        return !!(extendFlags&4);
    };
    if(touch(mate[s],false)){
        todo|=32;
        if(h==9&&board[mate[s]]==7&&!(extendFlags&8))return 32;
    }
    for(int a=0;a<4;a++){
        int t=nxt[s][a];
        if(t/4!=s/4||(t!=s&&touch(mate[t],true)))todo|=1u<<a;
    }
    return todo;
}
inline int dominant(const Vertex& u){return max_element(u.p,u.p+6)-u.p;}
inline int sample_rule(const State& z,int i,float u){
    style=i;int a=intent(z);
    float s=style==0?.05f:style==1?.035f:.025f;
    if(a<0)s+=(1-s)*(a==-1?.15f:i==2?.1f:.25f);
    if(u<s)return min(4,int((u/s)*5));
    return a<0?4:a;
}
// Seed the Bellman envelope with long paths where both cooks complete frequent orders.

