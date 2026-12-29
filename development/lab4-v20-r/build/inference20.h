// Model-based improvement of a response to a population of cooks.
// Each learner sees only the visible physical state. The corpus is a set of starting points.
#include "peer19.h"
#include "dense19.h"
#include "motion20.h"
struct Sample{U key;uint8_t us,peer;uint16_t t;uint32_t r;};
struct Site{
    State z;float prior;float p[6]={0};
    int visits=0; int deployed=0;int move=-1; float margin=0;float val=0;float cover=0;
};
struct Edge {int k; float w;};
struct Action {int a,start,stop;float constant,mass;};
struct Decision19{U key;float advantage;float mass;int action,count;};
unordered_map<U,int> keys;
vector<Site> graph;
bool contact=false; bool tidy=false,closed19=false;int kind,limit19,version;
float rate19,gamma19;
int canon[MAXS],forced=-1;
int norm(int s){return canon[s];}
State restore(U v){
    State z{};
    z.items=(v>>34)&0xffffff;
    z.s[0]=(v>>25)&511;z.s[1]=(v>>16)&511;
    z.h[0]=((v>>13)&7)*2+1;z.h[1]=((v>>10)&7)*2+1;
    z.p[0]=(v>>5)&31;z.p[1]=v&31;
    return z;
}
inline U indexOf(State z){
    z.s[0]=norm(z.s[0]);
    if(kind==1)z.s[1]=norm(z.s[1]);
    return code(z);
}
void model(Site &e){
    State z=e.z;
    float* p=e.p;
    if(kind==3){
        for(int j=0;j<6;j++)actors[j].sample(z,j%2,p);
        for(int a=0;a<6;a++)p[a]/=6;
    }else if(kind==0){
        for(style=0;style<3;style++){
            if(forced>=0&&style!=forced)continue;
            float wt=forced>=0?1.f:(style==0?.40f:.30f);
            int a=intent(z);
            float s=style==0?.05f:style==1?.035f:.025f;
            if(a<0)s+=(1-s)*(a==-1?.15f:style==2?.10f:.25f);
            p[a<0?4:a]+=wt*(1-s);
            for(int j=0;j<5;j++)p[j]+=.2f*s*wt;
        }
    }else if(kind==1){
        for(int j=0;j<peers;j++){
            ownRole=j%2;
            bank[j].sample(z,130,bank[j].tmp,0,p);
        }
        for(int j=0;j<6;j++)p[j]=.974f*p[j]/peers+(j<5?.0052f:0);
        if(contact){
            for(int j=0;j<6;j++)p[j]*=.72f;
            for(style=0;style<3;style++){
                int a=intent(z);
                p[a<0?4:a]+=.28f/3;
            }
        }
    }else{
        for(int j=0;j<countpg;j++)pgset[j].sample(z,130,.98f,p);
        for(int j=0;j<6;j++)p[j]=.991f*p[j]/countpg+(j<5?.0018f:0);
    }
    ownRole=0;
}
inline int offer(State z,bool fresh){
    if(z.items>=0x1000000u)return -1;
    U key=indexOf(z);
    auto it=keys.find(key);if(it!=keys.end())return it->second;
    if(!fresh||int(graph.size())>=limit19)return -1;
    int n=graph.size();
    keys.emplace(key,n);
    Site e{z,evaluate(z)};
    e.val=e.prior;
    model(e);graph.push_back(e);
    return n;
}
inline int choices(const State&z,int *out){
    int c=0,s=z.s[0],f=mate[s],h=z.h[0];
    const bool active=z.p[0]<=20||(np>1&&z.p[1]<=20);
    const bool need=z.p[0]>20||(np>1&&z.p[1]>20);
    if(h==9&&board[f]==7){out[0]=5;return 1;}
    if(board[f]==2){
        if(h==1&&get(z.items,f)!=1)out[c++]=5;
        if(get(z.items,f)==1&&z.items<256&&
           ((h==3&&(!need||(contact&&useful[f])))|| (h==5&&!active)))out[c++]=5;
    }else if(valid(z,0,f))out[c++]=5;
    for(int a=0;a<4;a++){
        int v=nxt[s][a];if(norm(v)==norm(s))continue;
        int t=mate[v];
        if(v/4!=s/4||valid(z,0,t,true)||(board[t]==2&&((h==1&&get(z.items,t)!=1)||(h==3&&(!need||contact))||(h==5&&!active))))out[c++]=a;
    }
    out[c++]=4;return c;
}
void widen(int budget){
    using P=pair<float,int>;
    priority_queue<P> heap;
    vector<char> done(graph.size()+budget+1,0);
    int end=min(limit19,int(graph.size())+budget);
    for(int i=0;i<(int)graph.size();i++){
       auto&e=graph[i];if(e.visits||e.deployed)
         heap.push({logf(1+e.visits+e.deployed*4.f)+.3f*randf(),i});
    }
    while(!heap.empty()&&int(graph.size())<end){
       auto [cost,i]=heap.top();heap.pop();
       if(done[i])continue;done[i]=1;
       Site t=graph[i];int a[6],n=choices(t.z,a);
       for(int b=0;b<6;b++)if(t.p[b]>.001f){
          for(int j=0;j<n;j++){
             bool cover=t.deployed&&a[j]==t.move;
             if(!cover&&t.p[b]<(kind==0?.085f:.076f))continue;
             State x=t.z;int y=dyn(x,a[j],b);
             int id=offer(x,true);if(id<0||done[id])continue;
             float d=(cover?.18f:1.f)+.9f*(1-t.p[b])+.13f*(a[j]==4);
             if(x.items>t.z.items&&!relay)d+=.85f;
             heap.push({cost-d+(graph[id].prior+y-t.prior)*1.5f,id});
          }
       }
    }
}
void solve(int loops){
    int N=graph.size();vector<Action> acts;vector<Edge> edges;vector<int> ptr(N+1);
    acts.reserve(4*N);edges.reserve(10*N);
    vector<float> v(N),w(N);
    ownRole=0;
    float miss=(kind==0?.87f:.50f);
    for(int i=0;i<N;i++){
        auto&e=graph[i];v[i]=e.val;
        int a[6],n=choices(e.z,a);
        ptr[i]=acts.size();
        for(int j=0;j<n;j++){
            int m=a[j];Action r{m,int(edges.size()),0,0,0};
            for(int b=0;b<6;b++)if(e.p[b]>.00001f){
                float p=e.p[b];State u=e.z;int d=dyn(u,m,b);
                r.constant+=p*d;if(u.items>e.z.items)r.constant-=(contact?.035f:.15f)*p;
                int k=offer(u,false);
                if(k<0){r.constant+=gamma19*p*(evaluate(u)-miss);continue;}
                r.mass+=p;
                if(int(edges.size())>r.start&&edges.back().k==k)edges.back().w+=gamma19*p;
                else edges.push_back({k,gamma19*p});
            }
            if(r.mass<(kind==0?.48f:.30f)){edges.resize(r.start);continue;}
            r.stop=edges.size();
            acts.push_back(r);
        }
    }
    ptr[N]=acts.size();
    for(int t=0;t<loops;t++){
        for(int i=0;i<N;i++){
            float best=-1.e8f,second=-1.e8f;
            int choice=-1;
            for(int j=ptr[i];j<ptr[i+1];j++){
                auto&u=acts[j];float x=u.constant;
                for(int k=u.start;k<u.stop;k++)x+=v[edges[k].k]*edges[k].w;
                if(x>best){second=best;best=x;choice=j;}
                else if(x>second)second=x;
            }
            if(choice<0)w[i]=graph[i].prior-miss;
            else w[i]=best-rate19;
            if(t==loops-1){
                auto&e=graph[i];
                e.move=choice<0?-1:acts[choice].a;
                e.cover=choice<0?0.f:acts[choice].mass;
                e.margin=choice<0?0.f:min(best-second,.32f);
                e.val=w[i];
            }
        }
        v.swap(w);
    }
}
