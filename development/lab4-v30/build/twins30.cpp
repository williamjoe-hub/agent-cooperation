// Offline only. Compress the public asymmetric kitchen by retaining a facing exactly
// whenever it changes the effect of interacting. The two rooms share timers but no floor.
// Each state-action backup marginalizes a locally trained population's action probabilities.
#include "prefix25.h"
#include <cassert>
#include <cstdio>
#include <array>
#include <numeric>
using namespace std;
namespace Duo {
constexpr int H[]={1,3,5,9};
struct Slot {
    int cell, hand, facing; // -1 if inventory cannot interact with the station
    vector<int> pose;
    vector<int> common;
    int next[6];
};
struct Room{
    vector<Slot> v;
    int id[10][U];
    void init(int side) {
        v.clear();memset(id,-1,sizeof id);
        for(int h:H)for(int x=0;x<length;x++)if(board[x]==1&&(x%width<width/2)==(side==0)) {
            int none=-1;
            for(int d=0;d<4;d++){
                int y=x+offset[d],f=board[y];
                bool valid=h==1?(f==4||f==6):h==9?f==7:f==8;
                int pose=x*4+d;
                if(valid||none<0){
                    if(!valid)none=(int)v.size();
                    v.push_back({x,h,valid?y:-1,{},{}});
                }
                int sid=valid?int(v.size())-1:none;
                id[h][pose]=sid;
                auto& s=v[sid];
                s.pose.push_back(pose);
                // Prefer an orientation attainable by having just walked onto this square.
                if(board[x-offset[d]]==1||f>2)s.common.push_back(pose);
            }
        }
        for(auto& s:v){
            if(s.common.empty())s.common=s.pose;
            for(int a=0;a<6;a++)s.next[a]=id[s.hand][adj[s.pose[0]][a]];
        }
    }
} rooms[2];
int turn(int t){return t&&t<=20?t-1:t;}
int decode(int x){return x+(x>=20);}
int encode(int x){return x-(x>=21);}
struct Stoves{int t[2];int done()const{return encode(turn(t[0]))*23+encode(turn(t[1]));}};
int take(int side,int s,int a,Stoves&t,int&r){
    auto& z=rooms[side].v[s];
    int f=z.facing;
    if(a!=5||f<0)return z.next[a];
    int h=z.hand;
    if(board[f]==4)h=3;
    else if(board[f]==6)h=5;
    else if(board[f]==7){r++;h=1;}
    else if(board[f]==8){
        int& p=t.t[pot[f]];
        if(h==3&&p>20){p--;h=1;}
        else if(h==5&&p==0){p=23;h=9;}
    }
    return rooms[side].id[h][z.pose[0]];
}
int N[2];
int flat(int my,int p,int a,int b){return (p*N[my]+a)*N[1-my]+b;}
inline void logits(const Net& net,const World&z,float beta,float *sum){
    float x[Z],y[Z],r[6];
    memcpy(x,net.a,sizeof x);memcpy(y,net.b,sizeof y);memcpy(r,net.c,sizeof r);
    auto add=[&](int c,int k,float mul=1.f){
        if(mul)for(int j=0;j<Z;j++)x[j]+=net.A[c*26+k][j]*mul;
    };
    for(int j=0;j<2;j++){
        int s=z.pose[j],h=z.hand[j],c=s/4;
        add(c,j);add(c,2+4*j+s%4);
        if(h==3)add(c,23);if(h==5)add(c,22);
        if(h==9){add(c,18,3);add(c,21);}
    }
    for(int j=0;j<2;j++){
        int w=design[j],t=z.stage[j];
        if(t>20)add(w,16,23-t);
        else{add(w,18,3);add(w,20,t);if(!t)add(w,21);}
    }
    for(int j=0;j<Z;j++){
        float f=tanhf(x[j]);for(int k=0;k<Z;k++)y[k]+=net.B[j][k]*f;
    }
    for(int j=0;j<Z;j++){
        float f=tanhf(y[j]);for(int k=0;k<6;k++)r[k]+=net.C[j][k]*f;
    }
    float m=*max_element(r,r+6),mass=0;
    for(float& a:r){a=expf(beta*(a-m));mass+=a;}
    for(int k=0;k<6;k++)sum[k]+=r[k]/mass;
}
struct Edge{int to[6];float reward;int action;};
struct Row{int lo,hi;float prob[6];};
static vector<Row> nodes;
static vector<Edge> edges;
static int total=0;
static unsigned mix(unsigned x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);}
}
PUBLIC int duoInit(int* indices){
    using namespace Duo;
    for(int i=0;i<2;i++){
        rooms[i].init(i);N[i]=int(rooms[i].v.size());
        for(int h:H)for(int s=0;s<4*length;s++)*indices++=rooms[i].id[h][s];
    }
    return N[0]*1000+N[1];
}
PUBLIC int duoTeacher(int my,float temp,int repeats,float smooth,float* prob){
    using namespace Duo;
    World z={};
    const int n=N[0]*N[1]*23*23;
    for(int u=0;u<n;u++){
        const auto& a=rooms[my].v[(u/N[1-my])%N[my]];
        const auto& b=rooms[1-my].v[u%N[1-my]];
        int p=u/(N[0]*N[1]);
        z.hand[1]=a.hand;z.hand[0]=b.hand;
        z.stage[0]=decode(p/23);z.stage[1]=decode(p%23);
        float* pr=prob+6*u;
        fill(pr,pr+6,0.f);
        unsigned k=0;
        for(auto& nn:peers)for(int rep=0;rep<repeats;rep++){
            unsigned coin=mix(78251*u+4889*++k);
            z.pose[1]=a.common[coin%a.common.size()];
            z.pose[0]=b.common[(coin>>16)%b.common.size()];
            logits(nn,z,1/temp,pr);
        }
        for(int j=0;j<6;j++)pr[j]=(1-smooth)*(pr[j]/k)+smooth/6.f;
    }
    return n;
}
PUBLIC int duoGraph(int my,int i,const float* prob,float cost){
    using namespace Duo;
    int n=total=N[0]*N[1]*23*23;
    nodes.resize(n);edges.clear();edges.reserve(n*4);
    for(int u=0;u<n;u++){
        int a=(u/N[1-my])%N[my],b=u%N[1-my],p=u/(N[0]*N[1]);
        auto& A=rooms[my].v[a];auto& B=rooms[1-my].v[b];
        auto& row=nodes[u];
        row.lo=(int)edges.size();
        memcpy(row.prob,prob+u*6,sizeof row.prob);
        for(int act=0;act<6;act++){
            if(act<4&&A.next[act]==a)continue;
            if(act==5&&A.facing<0)continue;
            Edge g={};g.action=act;
            bool used=false;
            for(int mate=0;mate<6;mate++){
                Stoves t{{decode(p/23),decode(p%23)}};int count=0,x,y;
                if(i){y=take(1-my,b,mate,t,count);x=take(my,a,act,t,count);}
                else{x=take(my,a,act,t,count);y=take(1-my,b,mate,t,count);}
                g.to[mate]=flat(my,t.done(),x,y);
                g.reward+=count*row.prob[mate];
                used|=x!=a;
            }
            if(!used&&act==5)continue;
            if(act==4)g.reward-=cost;
            edges.push_back(g);
        }
        row.hi=(int)edges.size();
    }
    return edges.size();
}
PUBLIC float duoSolve(int nsteps,float gamma,float *v,float *q,unsigned char* act){
    using namespace Duo;
    float* before=v;float* after=q;
    for(int step=0;step<nsteps;step++){
        for(int j=0;j<total;j++){
            const auto &node=nodes[j];
            float best=-1e10f;int ux=4;
            for(int k=node.lo;k<node.hi;k++){
                const auto& edge=edges[k];
                auto x=edge.to;
                float value=0.f;
                for(int u=0;u<6;u++)value+=node.prob[u]*before[x[u]];
                value=edge.reward+gamma*value;
                if(value>best){best=value;ux=edge.action;}
            }
            after[j]=best;act[j]=(unsigned char)ux;
        }
        swap(before,after);
    }
    if(before!=v)memcpy(v,before,sizeof(float)*total);
    return v[total-1];
}
PUBLIC void setup25(){chart24();}
