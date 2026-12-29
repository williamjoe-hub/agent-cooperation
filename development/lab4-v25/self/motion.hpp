// Offline only. Exact simultaneous movement reachability with one fixed actor.
#pragma once
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <deque>
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <limits>
#include <memory>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>
using namespace std;
using U=uint64_t;
using V=uint32_t;
constexpr int WIDTH=64, TARGETS=40;
static inline U bit(int x){ return U(1)<<x; }
static inline int first(U mask){return __builtin_ctzll(mask);}
static inline U mix(U x){
 x+=0x9e3779b97f4a7c15ULL;
 x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
 x=(x^(x>>27))*0x94d049bb133111ebULL;
 return x^(x>>31);
}
int memMB(){
 PROCESS_MEMORY_COUNTERS_EX p={};p.cb=sizeof(p);
 GetProcessMemoryInfo(GetCurrentProcess(),(PROCESS_MEMORY_COUNTERS*)&p,sizeof(p));
 return int(p.PrivateUsage/1048576);
}
void limitMB(int threshold=1120){if(memMB()>threshold)throw runtime_error("memory guard");}
double now(){
 static auto start=chrono::steady_clock::now();
 return chrono::duration<double>(chrono::steady_clock::now()-start).count();
}
struct FrameKey{
 U post,pre;int x;
 bool operator==(FrameKey const& y)const noexcept{return post==y.post&&pre==y.pre&&x==y.x;}
};
struct FKHash{size_t operator()(FrameKey const&k)const noexcept{return mix(k.post+mix(k.pre+bit(k.x)));}};
struct Span{V start=0;uint8_t n=0;bool built=false;};
struct Choice{V target;uint8_t d;bool early;};
struct Frame{
 FrameKey key;
 Span offsets[TARGETS*2];
 explicit Frame(FrameKey k):key(k){}
};
struct Move{int pos,action;};
struct Edge{int row;int a,b;};
struct Segment{int src,dst,d,flip;};
struct Motion{
 int P,F,L=0;
 int pose[WIDTH],at[TARGETS],site[TARGETS];
 int pm[WIDTH][5];
 vector<Move> moves[WIDTH];
 vector<vector<Edge>> successors;
 U canmove[TARGETS][WIDTH]={};
 vector<vector<U>> reach;
 deque<Frame> frames;
 unordered_map<FrameKey,int,FKHash> numbers;
 vector<Choice> choices;
 U full;
 int idx(int g,int y)const{return g*F+y;}
 int cell(int p)const{return pose[p]>>2;}
 int row(int a,int b)const{return a*P+b;}
 int rev(int i)const{return (i%P)*P+i/P;}

 void read(istream &f){
  if(!(f>>P>>F)||P>WIDTH||F>TARGETS)throw runtime_error("unsupported geometry");
  full=bit(F)-1;
  for(int p=0;p<P;p++){
   f>>pose[p];for(int j=0;j<5;j++)f>>pm[p][j];
   U used=0;
   for(int j:{4,0,1,2,3}){
    int x=pm[p][j];
    if(!(used&bit(x))){used|=bit(x);moves[p].push_back({x,j});}
   }
  }
  for(int i=0;i<F;i++)f>>at[i]>>site[i];
  successors.resize(P*P);
  for(int i=0;i<P;i++)for(int j=0;j<P;j++)if(cell(i)!=cell(j)){
   auto &out=successors[row(i,j)];
   for(auto a:moves[i])for(auto b:moves[j]){
    if(cell(a.pos)==cell(b.pos)||(cell(a.pos)==cell(j)&&cell(b.pos)==cell(i)))continue;
    out.push_back({row(a.pos,b.pos),a.action,b.action});
   }
   if(i<F)for(auto a:moves[j])if(cell(a.pos)!=cell(i))canmove[i][j]|=bit(a.pos);
  }
  reach.emplace_back(P*P*F,0);
  for(int x=0;x<F;x++)for(int j=0;j<P;j++)if(cell(x)!=cell(j))reach[0][idx(row(x,j),x)]=bit(j);
  while(true){
   auto const& prev=reach.back();
   vector<U> next(prev.size(),0);
   for(int i=0;i<P*P;i++)for(auto e:successors[i]){
    U*dest=next.data()+i*F;
    U const*src=prev.data()+e.row*F;
    for(int j=0;j<F;j++)dest[j]|=src[j];
   }
   if(prev==next)break;
   if(reach.size()>51)throw runtime_error("excess movement depth");
   reach.push_back(move(next));
  }
  L=int(reach.size())-1;
  if(!f)throw runtime_error("malformed input");
  cerr<<"motion "<<P<<" poses "<<F<<" targets "<<L<<" radius "<<now()<<"s\n";
 }
 inline int frame(int x,U next,U pre=0){
  FrameKey key{next,pre&full,x};
  auto result=numbers.emplace(key,int(frames.size()));
  if(result.second){
   if(frames.size()>220000)throw runtime_error("frame capacity");
   frames.emplace_back(key);
  }
  return result.first->second;
 }
 inline U shift(int y,U pre)const{
  U next=0;
  for(;pre;pre&=pre-1)next|=canmove[y][first(pre)];
  return next;
 }
 inline U before(int prior,int flip,int y,int dt)const{
  auto const&k=frames[prior].key;
  U ret=0;
  for(U x=k.post;x;x&=x-1){
   int p=first(x);
   ret|=reach[dt][idx(flip?row(p,k.x):row(k.x,p),y)];
  }
  return ret;
 }
 void build(int prior,int id){
  int flip=id/F,y=id%F;
  auto &part=frames[prior].offsets[id];
  part.built=true;part.start=choices.size();
  auto const& key=frames[prior].key;
  if(flip&&(key.pre&bit(y)))choices.push_back({V(frame(y,bit(key.x))),0,true});
  U end=before(prior,flip,y,L);
  if(end){
   U previous=0;
   for(int dt=0;dt<=L;dt++){
    U pre=before(prior,flip,y,dt);
    if(!pre)continue;
    bool early=bool(pre&~previous);
    previous=shift(y,pre);
    if(early||at[y]==3||at[y]==4)choices.push_back({V(frame(y,previous,pre)),uint8_t(dt+1),early});
    if(pre==end)break;
   }
  }
  part.n=uint8_t(choices.size()-part.start);
 }
 template<class E>
 inline void visits(int prior,int flip,int y,int minimum,int lag,E emit){
  int id=y+flip*F;
  Span &part=frames[prior].offsets[id];
  if(!part.built)build(prior,id);
  int first_d=999;
  for(int k=0;k<part.n;k++){
   auto e=choices[part.start+k];
   if(!e.d){if(minimum==0)emit(int(e.target),0);continue;}
   int d=e.d;
   if(d<minimum){
    if(k+1<part.n)continue;
    d=minimum;
   }
   if(first_d==999)first_d=d;
   if(d>first_d+lag)break;
   if(d==first_d||e.early)emit(int(e.target),d);
  }
 }
 string reconstruct(vector<Segment>const&route,int role=0)const{
  if(route.empty())return {};
  int peer=first(frames[route.back().dst].key.post);
  bool sync=false;
  vector<pair<string,int>> reverseSteps;
  for(int i=int(route.size())-1;i>=0;i--){
   auto seg=route[i];auto x=frames[seg.src].key;int y=frames[seg.dst].key.x;
   if(!seg.d){if(sync||!seg.flip)throw runtime_error("bad simultaneous");sync=true;peer=y;continue;}
   int m=min(seg.d-1,L);
   int target=-1,other=-1,last=-1,current=-1;
   for(U q=x.post;q&&other<0;q&=q-1){
    int original=first(q);
    current=row(x.x,original);
    U possible=reach[m][idx(seg.flip?rev(current):current,y)];
    if(sync){
     if(possible&bit(peer)){other=original;target=peer;last=5;}
    }else{
     while(possible){
      int v=first(possible);possible&=possible-1;
      if(canmove[y][v]&bit(peer)){
       other=original;target=v;
       for(auto move:moves[v])if(move.pos==peer){last=move.action;break;}
       break;
      }
     }
    }
   }
   if(other<0||last<0)throw runtime_error("no legal predecessor");
   string steps(seg.d-1-m,char(28));
   for(int t=m-1;t>=0;t--){
    bool ok=false;
    for(auto e:successors[current]){
     if(reach[t][idx(seg.flip?rev(e.row):e.row,y)]&bit(target)){
      current=e.row;steps.push_back(char(6*e.a+e.b));ok=true;break;
     }
    }
    if(!ok)throw runtime_error("failed reconstruction");
   }
   steps.push_back(char(seg.flip?last*6+5:30+last));
   reverseSteps.emplace_back(move(steps),seg.flip^int(sync));
   peer=other;sync=false;
  }
  if(sync)throw runtime_error("simultaneous at start");
  string out;
  for(auto it=reverseSteps.rbegin();it!=reverseSteps.rend();++it){
   for(int a:it->first)out.push_back(char(48+(role?(a%6)*6+a/6:a)));
   role^=it->second;
  }
  return out;
 }
};
