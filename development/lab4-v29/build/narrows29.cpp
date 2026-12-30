// In-situ policy improvement for recurring cooperative loops.
// Offline only. Never deploy local player models or simulated traces.
#include "orbit27.cpp"
#include <unordered_map>
#include <cmath>
#include <array>
#include <vector>
#include <cstdint>
namespace Narrows {
using K=uint64_t;
using i16=int16_t;
using A=std::unordered_map<K,int>;
static int canon[4*MAXF];
static const Fn *basefn;
static A finalplay;
static A shifts;
static int interval=0,beginning=0,ending=0;
static int mode=0;
constexpr int RECORDS=14;
static uint64_t ticks=0;
PUBLIC int launchNarrows(const Fn *fn,int rows,const K*keys,const B*actions){
    basefn=fn;
    for(int c=0;c<length;c++)if(board[c]==1){
        int co=-1;
        for(int j=0;j<4;j++){
            int w=4*c+j;
            if(board[c+offset[j]]==1){if(co<0)co=w;canon[w]=co;}
            else canon[w]=w;
        }
    }
    finalplay.clear();
    finalplay.reserve(rows*2);
    for(int q=0;q<rows;q++)finalplay.emplace(keys[q],actions[q]);
    return sizeof(Seer);
}
PUBLIC void changeNarrows(int count,const K*steps,const B*acts,int l,int r,int gap,int flags){
    shifts.clear();
    for(int q=0;q<count;q++)shifts.emplace(steps[q],acts[q]);
    interval=gap;beginning=l;ending=r;mode=flags;
}
// Own direction is retained. Opponent direction and both hands are public observations.
inline K code(const World &z,int i,int pose,K upper){
    return (upper<<34)|(K(pose)<<25)|(K(z.pose[i^1])<<16)|((z.hand[i]>>1)<<13)|((z.hand[i^1]>>1)<<10)|(z.stage[0]<<5)|z.stage[1];
}
inline K location(const World&z,int i,int a,int t){
    for(int c=0;c<length;c++)if(z.stock[c])return 0;
    int u=z.pose[i];
    if(mode&1)u=canon[u];
    return code(z,i,u,1+a);
}
inline int final(const Seer&m,const World&z,int i,int t){
    if(m.tail>=5||m.memo.blocked>=3||t<296)return -1;
    K inv=0;
    for(int c=length-1;c>=0;c--){
        if(!z.stock[c])continue;
        inv=(inv<<8)+c+(z.stock[c]==5?82:z.stock[c]==9?164:0);
        if(inv>=16777216)return -1;
    }
    K key=code(z,i,canon[z.pose[i]],inv);
    int a=-1;
    if(inv<65536){
        auto pos=finalplay.find(key|(K(416-t)<<54));
        if(pos!=finalplay.end())a=pos->second;
    }
    if(a<0){
        auto pos=finalplay.find(key);
        if(pos!=finalplay.end())a=pos->second;
    }
    if(a==m.last&&m.tail>=2&&a!=4)return -1;
    return a;
}
struct Actor:Seer{
    int pick=-1,begin=0,start=0,role=0,late=1,previous=-100;
    int policy(const World&z,int t){
        int i=role;
        int a=late?final(*this,z,i,t):-1;
        if(a>=0){pick=-1;return a;}
        a=pick<0?-1:action(z,i,t,pick,t-begin);
        if(a>=0)return a;
        float x[NIN+16],h[NA];
        int features_used=features(z,i,t,x,h);
        assert(features_used==NIN);
        pick=basefn->choose(x,h,0,true);
        begin=t;a=action(z,i,t,pick,0);
        return a<0?4:a;
    }
    int next(const World&z,int t,int a,K key){
        if(key&&t>=beginning&&t<ending&&t-previous>=interval){
            auto iter=shifts.find(key);
            if(iter!=shifts.end()){
                previous=t;pick=-1;
                return iter->second;
            }
        }
        return a;
    }
    void update(const World&z,const World&y,int a,int t){
        note(z,y,role,a,t+1);
        if(pick>=0&&interrupt(z,y,role,a,t+1-begin,pick))pick=-1;
    }
};
struct Frame{
    World z;
    Actor actor;
    int t,opponent,game,seq;
};
static A candidate;
struct Set{
    int n=0;
    std::vector<Frame> frames;
};
static std::vector<Set> pool;
static std::vector<K> indices;
static int per=0;static mt19937 randoms;
PUBLIC void sampleNarrows(int count,const K*keys,int maximum,int seed){
    candidate.clear();pool.clear();indices.clear();
    pool.resize(count);per=maximum;randoms.seed(seed);
    for(int j=0;j<count;j++){
        candidate.emplace(keys[j],j);indices.push_back(keys[j]);
        pool[j].frames.reserve(maximum);
    }
}
inline void collect(K key,const Actor&actor,const World&z,int t,int game,int opponent,int seq){
    auto found=candidate.find(key);if(found==candidate.end())return;
    Set&entry=pool[found->second];
    int u=++entry.n;
    if(u<=per)entry.frames.push_back(Frame{z,actor,t,opponent,game,seq});
    else{
        int rnd=randoms()%u;
        if(rnd<per)entry.frames[rnd]=Frame{z,actor,t,opponent,game,seq};
    }
}
// Inputs are [role, local stochastic actor number, start step, use finite horizon continuation].
PUBLIC int runNarrows(int games,int stride,const int*info,const i16*logs,const float*noise,i16*output,K*observed,i16*episodes,int record){
    n=1;
    int used=0;
    for(int b=0;b<games;b++){
        const auto data=info+4*b;
        int i=data[0],j=1-i,q=data[1],fork=data[2],late=data[3];
        const auto raw=logs+stride*4*b;
        int v[2];v[i]=raw[0];v[j]=raw[1];
        reset24(v);
        Actor mem;
        mem.role=i;mem.start=fork;mem.late=late;mem.initialize(all[0],i);
        int changes=0,total=0,block=0,lag=0,last=0,first=0;
        for(int t=0;t<400;t++){
            auto z=all[0];K k=0;
            int a,r;
            if(t<fork){
                auto f=raw+4*t;
                if(t>=stride||z.pose[i]!=f[0]||z.pose[j]!=f[1])return -(b+1);
                a=f[2];r=f[3];
            }else{
                int old=mem.policy(z,t);
                k=location(z,i,old,t);
                a=mem.next(z,t,old,k);
                changes+=old!=a;
                if(record&&k&&a==old&&t>=beginning&&t<ending&&t-mem.previous>=interval)
                    collect(k,mem,z,t,b,q,b*400+t);
                r=peers[q].sample(z,t,1.f,j,noise[b*400+t]);used++;
            }
            if(observed)observed[b*400+t]=k;
            B actions[2],events[2][NF];
            actions[i]=a;actions[j]=r;
            move24(actions,events[0]);
            mem.update(z,all[0],a,t);
            int delivered=events[0][5]+events[1][5];
            int chosen=events[0][4]+events[1][4];
            total+=delivered;block+=events[i][8];
            if(delivered){last=t+1;if(!first)first=last;}
            if(episodes){
                i16 *e=episodes+(400*b+t)*12;
                e[0]=z.pose[i];e[1]=z.pose[j];e[2]=z.hand[i];e[3]=z.hand[j];e[4]=z.stage[0];e[5]=z.stage[1];
                e[6]=a;e[7]=r;e[8]=all[0].hand[i];e[9]=all[0].hand[j];e[10]=delivered;e[11]=changes;
            }
            lag+=400-t*(chosen>0);
        }
        auto v0=output+6*b;
        v0[0]=total;v0[1]=changes;v0[2]=block;v0[3]=first;v0[4]=last;v0[5]=mem.empty;
    }
    return used;
}
void credit(float*out,int a,Frame f,const float *noise,int steps,int seq){
    all[0]=f.z;
    auto &mem=f.actor;
    int i=mem.role,j=1-i;
    int act=mem.next(f.z,f.t,a,0);
    int end=min(400,f.t+steps);
    int refresh=max(8,(end-f.t)/3);
    int count=0,jams=0,fed=0,taken=0,first=400;
    float smooth=0,weight=0,time=0;
    for(int t=f.t;t<end;t++){
        auto z=all[0];
        if(t>f.t){
            int old=mem.policy(z,t);
            act=mem.next(z,t,old,location(z,i,old,t));
        }
        int other=peers[f.opponent].sample(z,t,1.f,j,noise[t-f.t]);
        B acts[2],events[2][NF];acts[i]=act;acts[j]=other;
        move24(acts,events[0]);mem.update(z,all[0],act,t);
        int d=events[0][5]+events[1][5],k=events[0][4]+events[1][4],u=events[0][2]+events[1][2];
        count+=d;taken+=k;fed+=u;
        if(d)first=min(first,t-f.t+1);
        jams+=events[i][8]+events[j][8];
        float w=min(1.f,(end-t)*1.f/max(1,end-f.t-refresh));
        smooth+=(.138f*u+.17f*k+.416f*d)*w;
        weight+=w*d;
        time+=(.138f*u+.17f*k+.416f*d)*(end-t)*.0125f;
        ticks++;
    }
    out[0]=smooth;out[1]=weight;out[2]=time;out[3]=count;out[4]=fed;out[5]=taken;
    out[6]=jams;out[7]=first;out[8]=end;out[9]=end-f.t;out[10]=f.opponent;
    out[11]=i;out[12]=f.t;out[13]=seq;
}
inline bool legal(const World&z,int i,int a){
    int s=z.pose[i],h=z.hand[i],c=s/4+offset[s%4];
    if(a==5){
        if(board[c]==8)return (h==3&&z.stage[pot[c]]>20)||(h==5&&z.stage[pot[c]]==0);
        if(board[c]==7)return h==9;
        if(board[c]==6||board[c]==4)return h==1;
        return false;
    }
    return a==4||adj[s][a]!=s;
}
PUBLIC int testNarrows(int left,int right,int samples,int round,int seed,int depth,float*result,int*sampled){
    ticks=0;n=1;
    for(int s=left;s<right;s++){
        auto &entry=pool[s];K key=indices[s];
        int base=(key>>34)-1;
        auto &vec=entry.frames;
        sampled[(s-left)*2]=entry.n;sampled[(s-left)*2+1]=vec.size();
        if(vec.empty())continue;
        for(int q=0;q<samples;q++){
            uint32_t id=s*10559+(round+q)*1907;
            mt19937 rng(seed^id);
            int u=(round+q)%vec.size();
            auto &f=vec[u];int i=f.actor.role;
            float uniforms[400];for(int j=0;j<depth;j++)uniforms[j]=float(rng()>>8)/16777216.f;
            auto out=result+((s-left)*samples+q)*6*RECORDS;
            credit(out+base*RECORDS,base,f,uniforms,depth,f.game);
            int oldpose=adj[f.z.pose[i]][base];
            for(int a=0;a<6;a++){
                if(base==a||!legal(f.z,i,a)||(a<5&&base<5&&adj[f.z.pose[i]][a]==oldpose))continue;
                Frame other=f;
                other.actor.pick=-1;other.actor.previous=f.t;
                credit(out+a*RECORDS,a,other,uniforms,depth,f.game);
            }
        }
    }
    return int(ticks);
}
}

