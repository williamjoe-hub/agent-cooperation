#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <fstream>
#include <queue>
#include <map>
#include <unordered_map>
#include <deque>
#include <vector>
#include <tuple>
#include <chrono>
#include <string>
#include <cmath>
using namespace std;
using U=uint64_t;
using L=uint64_t;
constexpr int M=54,F=32,E=22;
inline U one(unsigned i){return 1ull<<i;}
#define EVERY(i,mm) for(U i##set=(mm),i;i##set&&(i=__builtin_ctzll(i##set),true);i##set&=i##set-1)
// Floor cells are numbered independently of their offsets in the grid.
// At most 54 cells and 31 station-facing poses are needed on the target maps.
int W,H,m,N,K,NS;
int cells[M],indexAt[128],pose[F],fac[F],src[F],place[F],site[F],ps[F],shelf[F],nshelf[128],dx[4];
char board[128];
U conn[M],reach[M],origin[F],targets[M],issue[256],canOrder[F];
int pot[2],whichPot[128],potCandidates[2*F],potIndex[F],npf;
U nearby(U s){
    U q=0;
    EVERY(i,s)q|=conn[i];
    return q;
}
U ready(U s){
    U q=0;
    EVERY(i,s)q|=reach[i];
    return q;
}
void init(){
    cin>>m>>W>>H;
    fill(indexAt,indexAt+128,-1);
    int np=0;
    for(int i=0;i<W*H;i++){
        cin>>board[i];
        if(board[i]=='.'){ assert(N<M);indexAt[i]=N;cells[N++]=i;}
        if(board[i]=='P'){ assert(np<2);whichPot[i]=np;pot[np++]=i;}
    }
    assert(np==2||np==1);
    cin>>NS;
    for(int i=0;i<NS;i++){int c;cin>>c;nshelf[c]=i+1;assert(board[c]=='W');}
    dx[0]=-W;dx[1]=W;dx[2]=1;dx[3]=-1;
    for(int i=0;i<N;i++){
        int c=cells[i];
        conn[i]=one(i);
        for(int d=0;d<4;d++){
            int f=c+dx[d];
            if(indexAt[f]>=0){ conn[i]|=one(indexAt[f]);continue;}
            if(board[f]=='W'&&!nshelf[f]) continue;
            int j=K++;
            assert(j<F);
            place[j]=i;site[j]=f;ps[j]=whichPot[f];
            pose[j]=4*c+d;fac[j]=board[f];
            shelf[j]=nshelf[f]-1;
            src[j]=indexAt[c-dx[d]];
            origin[j]=one(i)|(src[j]>=0?one(src[j]):0);
            issue[fac[j]]|=one(j);
            if(fac[j]=='P'){potCandidates[npf]=j;potIndex[j]=npf++;}
            targets[i]|=one(j);
            EVERY(k,origin[j])reach[k]|=one(j);
        }
    }
    assert(npf<8);
}
// The most recent interaction anchors one cook at station pose a.
// The bitsets retain all possible cells and station poses of the partner,
// plus the poses with which that partner could interact on the same tick.
struct Geom{
    U cellsB,facesB,simB;
    int a;
    bool operator==(const Geom& g)const{return a==g.a&&cellsB==g.cellsB&&facesB==g.facesB&&simB==g.simB;}
};
struct GH{
    size_t operator()(const Geom&x)const{
        return x.a*1293111311u^x.cellsB*1102912201u^x.facesB*19260817u^x.simB*268641729u;
    }
};
struct Arc{
    int dest=0; // geometry index
    int8_t dt=-1;
    int8_t spare=0;
};
struct GeomData{
    Geom g;
    bool done=false;
    Arc first[2*F];
    Arc pos[2*F]; // if simultaneous is unavailable or undesirable
    uint16_t delayed[2*F][E+1];U extra[2*F][E+1];
};
deque<GeomData> geo;
unordered_map<Geom,int,GH> gid;
int intern(Geom g){
    auto p=gid.emplace(g,geo.size());
    if(p.second){
        auto&r=geo.emplace_back();r.g=g;
        if(geo.size()>=65535){cerr<<"geometry overflow "<<geo.size()<<endl;abort();}
    }
    return p.first->second;
}
int joint(int a,int b){
    assert(place[a]!=place[b]);
    return intern({one(place[b]),one(b),0,a});
}
int freeInitial(int a){
    U mask=(N==64?~0ull:one(N)-1)&~one(place[a]);
    U f=(one(K)-1)&~targets[place[a]];
    return intern({mask,f,f,a});
}
// A row in the un-oriented reachability matrix lists all possible positions
// of chef B for each position of A. During a move from i to j exclude both
// collisions and swaps. Projection to poses is needed only one tick before
// the next interaction.
struct Matrix{
    U r[M],c[M];
    void transpose(){
        memset(c,0,sizeof c);
        for(int i=0;i<N;i++)EVERY(j,r[i])c[j]|=one(i);
    }
    void advance(){
        U t[M]={};
        for(int i=0;i<N;i++){
            if(!r[i])continue;
            U mask=nearby(r[i]);
            EVERY(j,conn[i]){
                U b=mask&~one(j);
                if(i!=int(j)&&(r[i]&conn[i])==one(j))b&=~one(i);
                t[j]|=b;
            }
        }
        memcpy(r,t,sizeof t);transpose();
    }
};
// Compute exact collision-free projections for every interaction delay
// up to one cooking interval plus two movement ticks.
int expandGeometry(int key){
    auto &o=geo[key];if(o.done)return key;o.done=true;
    auto g=o.g;
    auto install=[&](int p,int j,int dt,int dst){
        int k=p*F+j;
        if(o.first[k].dt<0)o.first[k]={dst,int8_t(dt)};
        if(dt&&o.pos[k].dt<0)o.pos[k]={dst,int8_t(dt)};
        o.delayed[k][dt]=dst+1;
    };
    EVERY(j,g.simB)install(1,j,0,joint(j,g.a));
    auto advanceOne=[&](int p,int j,int dt,U b,U f){
        assert(!(b&one(place[j])));
        if(!b)return;
        int q=intern({nearby(b)&~one(place[j]),ready(b)&~targets[place[j]],f,j});
        install(p,j,dt,q);
    };
    advanceOne(0,g.a,1,g.cellsB,g.facesB);
    EVERY(j,g.facesB)advanceOne(1,j,1,one(place[g.a]),one(g.a));
    Matrix R={};
    R.r[place[g.a]]=g.cellsB;R.transpose();
    for(int d=2;d<=E;d++){
        for(int p=0;p<2;p++){
            U *row=p?R.c:R.r;
            for(int j=0;j<K;j++){

                int q=place[j];
                U b=0,f=0;
                EVERY(i,origin[j]){
                    U prev=row[i];
                    if(!prev)continue;
                    U mask=nearby(prev)&~one(q),poses=ready(prev)&~targets[q];
                    if(int(i)!=q&&(prev&one(q))){
                        if((prev&conn[i])==one(q))mask&=~one(i);
                        EVERY(u,targets[i])if((prev&origin[u])==one(q))poses&=~one(u);
                    }
                    b|=mask;f|=poses;
                }
                advanceOne(p,j,d,b,f);
            }
        }
        R.advance();
    }

    for(int p=0;p<2;p++)for(int j=0;j<K;j++){
        int k=p*F+j;
        int st=o.first[k].dt;
        if(st<0)continue;
        for(int e=max(1,st);e<=E;e++){
            if(!o.delayed[k][e])continue;

            auto a=geo[o.delayed[k][e]-1].g;
            for(int u=e+1;u<=E;u++){
                a.simB=a.facesB;
                a.facesB=ready(a.cellsB)&~targets[place[j]];
                a.cellsB=nearby(a.cellsB)&~one(place[j]);
                auto b=geo[o.delayed[k][u]-1].g;
                if((b.cellsB&~a.cellsB)||(b.facesB&~a.facesB)||(b.simB&~a.simB)){
                    o.extra[k][e]|=one(u);
                    a=b;
                }
            }
            if(fac[j]!='P')break;
        }
        // A second interaction on this tick completes a pair. Delaying by
        // a tick is useful when the physically first chef must act first.
        if(st==0)o.extra[k][0]=one(1)|o.extra[k][1];
    }
    return key;
}
void report(){
    cerr<<"map "<<m<<" N "<<N<<" K "<<K<<" geo "<<geo.size()<<" sizeof(GeomData)="<<sizeof(GeomData)<<endl;
    for(int j=0;j<K;j++)cerr<<j<<":"<<char(fac[j])<<"@"<<pose[j]/4<<" #"<<pose[j]<<" ~"<<site[j]<<" ";
    cerr<<endl;
}

