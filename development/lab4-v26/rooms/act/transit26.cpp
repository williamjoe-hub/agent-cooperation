// Off-line SMDP for a visibly active teammate. Transition through a full stocking job.
#include "partner.h"
#include "exact26.h"
#include <unordered_map>
#include <iostream>
#include <iomanip>
#include <chrono>
using Key=uint64_t;
static constexpr int shelf[]={12,21,30,39,14,23,41};
static constexpr int task[]={9,32,6,61,17,12,21,30,39,14,23,41};
static int current_style=0,extras=0;
static unsigned target_mask=0;
static float discount[64],penalty=0;
static bool nodebug=false;
static int bits[128];
Key code26(const World&z,int i=0){
    Key v=(z.pose[i]+(z.pose[1-i]<<8)+(z.hand[i]<<16)+(z.hand[1-i]<<20)+(z.stage[0]<<24));
    v|=Key(z.stage[1])<<29;
    for(int c=0;c<length;c++)if(z.stock[c]){
        if(z.stock[c]!=3||!bits[c])return 0;
        v|=Key(bits[c])<<34;
    }
    return v;
}
World unpack26(Key v){
    World z{};
    z.pose[0]=v&255;z.pose[1]=(v>>8)&255;
    z.hand[0]=(v>>16)&15;z.hand[1]=(v>>20)&15;
    z.stage[0]=(v>>24)&31;z.stage[1]=(v>>29)&31;
    for(int c:shelf)if((v>>34)&bits[c])z.stock[c]=3;
    return z;
}
void prepare26(int style,int extra,float gamma){
    current_style=style;extras=extra;
    for(int i=0;i<7;i++)bits[shelf[i]]=1<<i;
    for(int t=0;t<64;t++)discount[t]=powf(gamma,t);
    n=1;chart24();
}
struct Arc{
    int to;
    B job,dt,paid,paid2;
};
struct Vertex{
    Key key;
    int start;
    short count;
    B best,rank;
    float value;
    float residual;
};
static unordered_map<Key,int> ids;
static vector<Vertex> nodes;
static vector<Arc> edges;
static int cap=0;
int visit26(Key v){
    if(!v)return -1;
    auto j=ids.find(v);
    if(j!=ids.end())return j->second;
    if(nodes.size()>=cap)return -1;
    int idx=int(nodes.size());
    ids.emplace(v,idx);
    nodes.push_back(Vertex{v,0,0,255,0,0,0});
    return idx;
}
inline bool can26(const World&z,int a){
    int p=z.pose[0]/4,x=p%9,h=z.hand[0],g=z.hand[1];
    if(a==0)return h==1;
    if(a==1)return h==3&&z.stage[1]>20;
    if(a==2)return (extras&4)&&h==3&&z.stage[0]>20;
    if(a==3)return (extras&8)&&h==1&&min(z.stage[0],z.stage[1])<=20&&g!=5&&x>=4;
    if(a==4)return h==9;
    if(a<9)return h==1&&x>=4&&z.stock[task[a]]||h==3&&x<=2&&!z.stock[task[a]];
    if(a>=10&&!(extras&(1<<(a-10))))return false;
    if(a==11&&x==4&&p==13&&!(extras&16))return false;
    return x<=4&&h==3&&!z.stock[task[a]]&&(z.stage[0]>20||z.stage[1]>20||(extras&16));
}
inline bool run26(const World&before,int job,Arc&arc){
    all[0]=before;
    auto&z=all[0];int c=task[job],h=z.hand[0];int paid=0,paid2=0;
    for(int t=1;t<=26;t++){
        if(job>=5&&z.stock[c]!=before.stock[c])return false;
        int s=z.pose[0],q=z.pose[1];
        auto u=paths(s)[c];int a=u.first;
        if(a==5&&board[c]==8&&h==5&&z.stage[pot[c]]>0)a=4;
        int r=greedy26(z,1,current_style);
        if(r<0)r=4;
        if(a<4&&adj[s][a]/4==q/4&&adj[q][r]/4==q/4){
            auto f=paths(s,q/4)[c];
            if(f.d<90&&f.d<=u.d+4)a=f.first;
        }
        B actions[]={B(a),B(r)},raw[2][NF];
        move24(actions,raw[0]);
        if(raw[0][5]+raw[1][5]){
            if(!paid)paid=t;else paid2=t;
        }
        if(z.hand[0]!=h){
            arc=Arc{-1,B(job),B(t),B(paid),B(paid2)};
            return true;
        }
        if(a==5 || (raw[0][8]&&z.pose[1]==q&&z.pose[0]==s&&raw[1][9]))return false;
        if(z.hand[0]==3&&c==32&&z.stage[1]<=20)return false;
    }
    return false;
}
static void expand26(size_t start=0){
    for(size_t j=start;j<nodes.size();j++){
        auto z=unpack26(nodes[j].key);
        int a0=int(edges.size());
        for(int a=0;a<12;a++)if(can26(z,a)){
            Arc e;
            if(!run26(z,a,e))continue;
            int to=visit26(code26(all[0]));
            if(to>=0){e.to=to;edges.push_back(e);}
        }
        nodes[j].start=a0;
        nodes[j].count=int(edges.size())-a0;
    }
}
static int converge26(int iters,float eps){
    int epoch;
    for(epoch=0;epoch<iters;epoch++){
        float change=0;
        for(int j=int(nodes.size())-1;j>=0;j--){
            auto&v=nodes[j];int end=v.start+v.count;
            float top=0.f;int best=255;
            for(int l=v.start;l<end;l++){
                auto&e=edges[l];
                float x=discount[e.dt]*nodes[e.to].value;
                if(e.paid)x+=discount[e.paid];
                if(e.paid2)x+=discount[e.paid2];
                if(x>top){top=x;best=e.job;}
            }
            change=max(change,fabsf(top-v.value));
            v.value=top;v.best=best;
        }
        if(change<eps)break;
    }
    return epoch;
}
PUBLIC int solve26(int style,int option,int maxnodes,float gamma,int iters,Key *keys,float*values,int*stats){
    prepare26(style,option,gamma);
    ids.clear();edges.clear();nodes.clear();
    cap=maxnodes;ids.reserve(cap);
    for(int pos=0;pos<length;pos++)if(board[pos]==1)for(int a=0;a<4;a++)for(int g:{1,3})for(int stage:{22,23}){
        if(pos==10)continue;
        World z{};
        z.pose[0]=43;z.pose[1]=4*pos+a;z.hand[0]=3;z.hand[1]=g;
        z.stage[0]=23;z.stage[1]=stage;
        visit26(code26(z));
    }
    int roots=int(nodes.size());
    expand26();
    int it=converge26(iters,1.e-4f);
    int good=0;
    for(size_t j=0;j<nodes.size();j++){
        auto&v=nodes[j];
        keys[j]=(v.key<<8)|v.best;
        values[j]=v.value;
        if(v.best!=255)good++;
    }
    stats[0]=int(nodes.size());stats[1]=int(edges.size());stats[2]=roots;stats[3]=good;stats[4]=it;
    return 1;
}

