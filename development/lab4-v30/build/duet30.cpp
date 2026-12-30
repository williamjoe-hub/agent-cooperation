// Exact event scheduling on two disjoint floor components with shared stoves.
// An actor can walk while the other is acting. The signed lag is the time between
// their last interactions; extra lag beyond the longest route has no effect.
// Do not discard useful transfers, but do disallow storing the same object twice.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>
#include <stdexcept>
#include <cstdio>
#include <limits>
using namespace std;
namespace duet {
using U=uint64_t;
constexpr int L=324,T=14;
constexpr unsigned inf=30000;
struct Edge{int out;uint16_t dest;uint8_t role,dt;};
struct Node{U code;int off;uint16_t count;uint8_t flag;};
struct State{
    int pos[2],hand[2],pot[2],lag,items;
    U pack()const{
        return U(pos[0])|(U(pos[1])<<9)|(U(hand[0])<<18)|(U(hand[1])<<20)|
               (U(pot[0])<<22)|(U(pot[1])<<27)|(U(lag+T)<<32)|(U(items)<<37);
    }
    void unpack(U v){
        pos[0]=v&511;pos[1]=(v>>9)&511;hand[0]=(v>>18)&3;hand[1]=(v>>20)&3;
        pot[0]=(v>>22)&31;pot[1]=(v>>27)&31;lag=int((v>>32)&31)-T;items=v>>37;
    }
};
struct Model{
    const int *dist,*dest,*mask;
    int size,cap,bits;
    vector<int>hash,order;
    vector<Node> nodes;
    vector<Edge> edges;
    int index(const State&z){
        U value=z.pack();
        U u=value^(value>>31);
        u=(u*0x9e3779b97f4a7c15ull);int j=int(u>>(64-bits));
        while(hash[j]){
            if(nodes[hash[j]-1].code==value)return hash[j]-1;
            j=(j+1)&((1<<bits)-1);
        }
        if(nodes.size()>=size_t(cap))throw 1;
        int id=nodes.size();
        hash[j]=id+1;nodes.push_back({value,-1,0,0});
        return id;
    }
    void expand(int id){
        State v{};v.unpack(nodes[id].code);
        int start=edges.size();
        for(int i=0;i<2;i++){
            int h=v.hand[i],s=v.pos[i];
            int lag=i?v.lag:-v.lag;
            for(int j=0;j<size;j++){
                int r=dest[2*j],kind=dest[2*j+1];
                int into=dist[s*L+r];
                if(into>90)continue;
                if(into>T)throw 4;
                int dt=max(!i?1:0,into-max(0,lag));
                int hand=-1,changed=-1,stage=0;
                int items=v.items;
                int serve=0;
                if(kind==1||kind==2){
                    if(h)continue;
                    hand=kind;
                }else if(kind==3){
                    if(h!=3)continue;
                    hand=0;serve=1;
                }else if(kind<6){
                    changed=kind-4;
                    int t=v.pot[changed];
                    if(h==1&&t>20)hand=0,stage=t-1;
                    else if(h==2&&t<=20)hand=3,stage=23,dt=max(dt,t);
                    else continue;
                }else{
                    int shift=2*(kind-6),content=(items>>shift)&3;
                    if(!h&&content){
                        hand=content;items^=content<<shift;
                    }else if(h&&!content&&(mask[kind-6]&(1<<h))&&mask[10+s]==0){
                        hand=0;items|=h<<shift;
                    }else continue;
                }
                State u=v;u.pos[i]=r;u.hand[i]=hand;u.items=items;
                u.lag=min(T,dt+max(0,-lag))*(i?-1:1);
                for(int p=0;p<2;p++){
                    int n=v.pot[p];
                    u.pot[p]=p==changed?stage:n>20?n:max(0,n-dt);
                }
                int to=index(u);
                edges.push_back({serve?~to:to,uint16_t(r),uint8_t(i),uint8_t(dt)});
            }
        }
        nodes[id].off=start;nodes[id].count=edges.size()-start;
    }
    void visit(int id){
        Node&n=nodes[id];
        if(n.flag==2)return;
        if(n.flag)throw 2;
        n.flag=1;
        for(int j=n.off;j<n.off+n.count;j++)if(edges[j].out>=0)visit(edges[j].out);
        order.push_back(id);n.flag=2;
    }
    int solve(int count,const int*starts,int target,int*result,int16_t*plan,int*stats){
        bits=1;while((1u<<bits)<1.42*cap)bits++;
        hash.resize(1u<<bits);
        nodes.reserve(cap);
        edges.reserve(size_t(cap)*4);
        vector<int> first(count);
        for(int j=0;j<count;j++){
            State z{};z.pos[0]=starts[2*j];z.pos[1]=starts[2*j+1];z.pot[0]=z.pot[1]=23;
            first[j]=index(z);
        }
        for(int j=0;j<int(nodes.size());j++)expand(j);
        int V=nodes.size();stats[0]=V;stats[1]=edges.size();
        hash.clear();hash.shrink_to_fit();
        order.reserve(V);
        for(int i=0;i<V;i++)visit(i);
        // A delivery makes the number of outstanding orders strictly smaller.
        // Every other arc is processed in topological order for this layer.
        vector<uint16_t> now(V),past(V);
        vector<uint8_t> choice(size_t(V)*(target+1),255);
        for(int goal=1;goal<=target;goal++){
            auto pick=choice.data()+size_t(goal)*V;
            for(int id:order){
                const Node&n=nodes[id];unsigned best=inf;int arg=255;
                for(int j=0;j<n.count;j++){
                    auto e=edges[n.off+j];int q=e.out;
                    unsigned val=e.dt+(q<0?past[~q]:now[q]);
                    if(val<best)best=val,arg=j;
                }
                now[id]=best;pick[id]=arg;
            }
            for(int j=0;j<count;j++)result[j*target+goal-1]=now[first[j]];
            now.swap(past);
        }
        for(int j=0;j<count;j++){
            int goal=target;
            while(goal&&result[j*target+goal-1]>400)goal--;
            int head=first[j],t=0,rem=goal;
            int16_t*q=plan+800*j;
            while(rem>0){
                auto &node=nodes[head];
                int a=choice[size_t(rem)*V+head];if(a>=node.count)throw 3;
                auto e=edges[node.off+a];
                t+=e.dt;if(t<1||t>400||q[2*(t-1)+e.role]!=-1)throw 5;
                q[2*(t-1)+e.role]=e.dest;
                if(e.out<0)head=~e.out,rem--;
                else head=e.out;
            }
        }
        return 0;
    }
};
}
extern "C" __declspec(dllexport) int duet30(const int*distance,const int*dest,const int*mask,int n,int cap,int count,
                 const int*starts,int target,int*result,int16_t*plan,int*stats){
    try{
        duet::Model v{};v.dist=distance;v.dest=dest;v.mask=mask;v.size=n;v.cap=cap;
        return v.solve(count,starts,target,result,plan,stats);
    }catch(int k){return k;}catch(...){return 99;}
}

