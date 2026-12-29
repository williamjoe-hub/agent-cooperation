// Offline event graph. An item may cross one or two designated counters in order.
#pragma once
#include "motion.hpp"
constexpr int MAXS=10;
struct Code{
 int frame,a,b,v,w;V shelves;
 U packed()const{
  return (U(frame)<<38)|(U(shelves)<<18)|(U(v)<<13)|(U(w)<<8)|(a<<4)|b;
 }
 static Code unpack(U k){
  return {int(k>>38),int((k>>4)&15),int(k&15),int((k>>13)&31),int((k>>8)&31),V((k>>18)&1048575)};
 }
};
inline int item(int h){return h?1+(h-1)%3:0;}
inline int stage(int h){return h?(h-1)/3:0;}
inline int decrement(int v,int dt){return v>20?v:max(v-dt,0);}
inline int credit(int h){return h?((item(h)==3?24:1)+2*stage(h)):0;}
struct Query{Code start;int horizon,target;};
struct EventGraph:Motion{
 int S=0,numberPots=0;
 int stages[MAXS][4]={};
 int deposit[TARGETS]={},take[TARGETS]={};
 int maxFood=3,maxDishes=2,early=23,lag=64;
 int minWait[2]={0,0};
 int ownedLimit=4;
 vector<Query> roots;
 vector<int> dest[10];
 void read(istream&f){
  Motion::read(f);
  f>>S>>numberPots>>maxFood>>maxDishes>>early>>lag>>minWait[0]>>minWait[1]>>ownedLimit;
  if(S>MAXS)throw runtime_error("too many counters");
  for(int i=0;i<S;i++)for(int h=1;h<=3;h++)f>>stages[i][h];
  for(int y=0;y<F;y++){
   f>>deposit[y]>>take[y];
   if(at[y]<2)dest[0].push_back(y);
   if(at[y]==2)for(int t=3;t<=9;t+=3)dest[t].push_back(y);
   if(at[y]==3||at[y]==4)for(int t=1;t<=9;t++)if(item(t)!=3)dest[t].push_back(y);
   if(at[y]>=5){
    if(take[y])dest[0].push_back(y);
    for(int t=1;t<=9;t++)if((deposit[y]&(1<<item(t)))&&stages[at[y]-5][item(t)]>stage(t))
     dest[t].push_back(y);
   }
  }
  int n;f>>n;
  for(int i=0;i<n;i++){
   int x,y,a,b,v,w,horizon,target;V shelves;
   f>>x>>y>>a>>b>>v>>w>>shelves>>horizon>>target;
   if(!f||x<0||x>=P||y<0||y>=P||v>23||w>23)throw runtime_error("query");
   roots.push_back({{frame(x,bit(y)),a,b,v,w,shelves},horizon,target});
  }
  cerr<<"read "<<n<<" queries, "<<S<<" shelves\n";
 }
 inline int quality(Code z)const{
  int q=(min(3,23-z.v)+min(3,23-z.w))*6+credit(z.a)+credit(z.b);
  V s=z.shelves;
  for(;s;){
   int j=__builtin_ctz(s)/2;
   int h=(s>>(j*2))&3;s^=h<<(j*2);
   q+=(h==3?23:0)+2*stages[j][h];
  }
  return q;
 }
 inline int orders(Code z)const{
  int q=(min(3,23-z.v)+min(3,23-z.w))*2;
  for(int t:{z.a,z.b})if(t)q+=item(t)==3?8:1;
  for(V s=z.shelves;s;s>>=2)if(s&3)q+=(s&3)==3?8:1;
  return q;
 }
 struct Tentative { Code z; int d,reward,flip; };
 int gap=50;
 template<class E>
 void each(Code z,E emit){
  Tentative pending[384];
  int n=0;
  int best[2]={90,90};
  auto collect=[&](Code u,int d,int reward,int flip){
   if(u.shelves==z.shelves || u.shelves<z.shelves)
    best[flip]=min(best[flip],d);
   if(n>=384)throw runtime_error("candidate count");
   pending[n++]={u,d,reward,flip};
  };
  int lh=item(z.a),rh=item(z.b);
  int food=(lh==1)+(rh==1),plates=(lh==2)+(rh==2),occupied=0;
  for(V s=z.shelves;s;s>>=2){
   food+=((s&3)==1);plates+=((s&3)==2);occupied+=bool(s&3);
  }
  int heat=(z.v<=20)+(numberPots==2&&z.w<=20);
  int need=max(0,z.v-20)+(numberPots==2?max(0,z.w-20):0);
  bool addOnion=food<need||(heat&&food<maxFood);
  bool addPlate=plates<maxDishes&&(heat>plates||(plates==0&&min(z.v,z.w)<=early)||(early>=23));
  for(int f=0;f<2;f++){
   int a=f?z.b:z.a,b=f?z.a:z.b;
   int h=item(a);
   for(int y:dest[a]){
    int s=at[y],hold=0,required=0,pot=-1,reward=0;
    V pile=z.shelves;
    if(s==0){if(!addOnion)continue;hold=1;}
    else if(s==1){if(!addPlate)continue;hold=2;}
    else if(s==2){reward=1;}
    else if(s<5){
     int old=s==3?z.v:z.w;
     if(h==1){if(old<=20)continue;pot=old-1;}
     else{if(old>20)continue;required=old;hold=3;pot=23;}
    }else{
     int j=s-5,off=2*j;
     int stored=(pile>>off)&3;
     if(!h){
      if(!stored||!(take[y]&(1<<stored)))continue;
      hold=stored;pile^=stored<<off;
     }else{
      if(stored||occupied>=ownedLimit)continue;
      pile|=h<<off;
     }
    }
    bool noB=item(b)!=2&&item(hold)!=2;
    visits(z.frame,f,y,required,lag,[&](int q,int d){
     int u=(s==3?pot:decrement(z.v,d)),v=(s==4?pot:decrement(z.w,d));
     if(noB){
      if(u<=minWait[0])u=0;
      if(v<=minWait[1])v=0;
     }
     collect(Code{q,hold,b,u,v,pile},d,reward,f);
    });
   }
  }
  for(int j=0;j<n;j++){
   auto const&e=pending[j];
   if(e.d>best[1-e.flip]+gap)continue;
   emit(e.z,e.d,e.reward,e.flip);
  }
 }
};
struct Arc{
 static V pack(V j,int d,int reward,int flip){
  return j|(V(d)<<24)|(V(reward)<<30)|(V(flip)<<31);
 }
 static V to(V e){return e&0xffffff;}
 static int d(V e){return (e>>24)&63;}
 static int reward(V e){return (e>>30)&1;}
 static int flip(V e){return e>>31;}
};
struct Index{
 vector<V> table;vector<U> key;
 V mask=0,cap=0;
 void setup(V n){
  cap=n;
  V length=1024;
  while(length<cap+cap/2)length*=2;
  table.assign(length,0);
  mask=length-1;key.reserve(cap);
 }
 inline V find(U z)const{
  V i=V(mix(z))&mask;
  while(table[i]){
   if(key[table[i]-1]==z)return table[i]-1;
   i=(i+1)&mask;
  }
  return UINT32_MAX;
 }
 inline V add(U z){
  V i=V(mix(z))&mask;
  while(table[i]){
   if(key[table[i]-1]==z)return table[i]-1;
   i=(i+1)&mask;
  }
  if(key.size()>=cap)throw overflow_error("node capacity");
  key.push_back(z);table[i]=key.size();return table[i]-1;
 }
 int size()const{return int(key.size());}
};
struct StateGraph:EventGraph{
 Index index;
 vector<V> ptr,edges,origin,seq;
 vector<uint8_t> rank;
 vector<vector<uint16_t>> eta;
 V edgecap;
 static constexpr int INF=9999;
 void init(int nodes,int arcs){
  edgecap=arcs;
  index.setup(nodes);ptr.reserve(nodes+1);rank.reserve(nodes);
  edges.reserve(arcs);seq.reserve(nodes);
 }
 void order(){
  ptr.push_back(edges.size());
  vector<int> end(256,0);seq.resize(rank.size());
  for(auto q:rank)end[q]++;
  for(int i=254;i>=0;i--)end[i]+=end[i+1];
  for(int i=int(seq.size())-1;i>=0;i--)seq[--end[rank[i]]]=i;
 }
 void build(){
  for(auto const&r:roots)origin.push_back(index.add(r.start.packed()));
  for(int i=0;i<index.size();i++){
   if((i&262143)==0){
    cerr<<"states "<<i<<"/"<<index.size()<<" edges "<<edges.size()<<" frames "<<frames.size()<<" choices "<<choices.size()<<" private "<<memMB()<<" t "<<now()<<"\n";
    limitMB(1370);
   }
   ptr.push_back(edges.size());
   Code z=Code::unpack(index.key[i]);
   int level=quality(z);
   rank.push_back(level);
   each(z,[&](Code u,int d,int reward,int flip){
    // Retrieving an item may reset the stage. The fixed point is computed below.
    auto j=index.add(u.packed());
    if(edges.size()>=edgecap)throw overflow_error("edge capacity");
    edges.push_back(Arc::pack(j,d,reward,flip));
   });
  }
  order();
  cerr<<"done "<<index.size()<<" states "<<edges.size()<<" arcs "<<frames.size()<<" frames "<<memMB()<<" MB "<<now()<<"s\n";
 }
 void prepare(){
  vector<V>().swap(index.table);
  vector<Choice>().swap(choices);
  numbers.clear();numbers.rehash(0);
 }
 void cost(int cap){
  int n=index.size();
  eta.emplace_back(2*n,0);
  for(int remaining=1;remaining<=cap;remaining++){
   if(memMB()+8*n/1048576>1650)throw runtime_error("dp memory guard");
   eta.emplace_back(2*n,INF);
   auto cur=eta.back().data(),prev=eta[remaining-1].data();
   int peak=INF;
   bool changed=true;int passes=0;while(changed){changed=false;passes++;for(V i:seq){
    int left=INF,right=INF;
    for(V j=ptr[i];j<ptr[i+1];j++){
     V e=edges[j];int duration=Arc::d(e);
     auto tail=(Arc::reward(e)?prev:cur)+(Arc::to(e)<<1);
     int r=Arc::flip(e);
     left=min(left,duration+tail[r]);
     if(duration)right=min(right,duration+tail[1-r]);
    }
    if(cur[2*i]>left||cur[2*i+1]>right){changed=true;cur[2*i]=left;cur[2*i+1]=right;}
    peak=min(peak,min(left,right));
   }
   if(passes>80)throw runtime_error("late convergence");} if(remaining%4==0||remaining==cap)
    cerr<<"n "<<remaining<<" min "<<peak<<" elapsed "<<now()<<" private "<<memMB()<<"\n";
   if(peak>420)break;
  }
 }
 string path(int start,int r,int n)const{
  vector<Segment> trace;
  int i=start;
  while(n>0){
   int expected=eta[n][2*i+r];
   bool good=false;
   for(V j=ptr[i];j<ptr[i+1];j++){
    V e=edges[j],k=Arc::to(e);
    int d=Arc::d(e),flip=Arc::flip(e);
    if(!d&&r)continue;
    if(d+eta[n-Arc::reward(e)][2*k+(r^flip)]!=expected)continue;
    trace.push_back({Code::unpack(index.key[i]).frame,Code::unpack(index.key[k]).frame,d,flip});
    r^=flip;i=k;n-=Arc::reward(e);good=true;break;
   }
   if(!good||trace.size()>1200)throw runtime_error("no continuation");
  }
  return reconstruct(trace,0);
 }
 void report(ostream&out,int tolerance){
  int matched=0;
  for(int i=0;i<int(roots.size());i++){
   int j=origin[i],target=roots[i].target,h=roots[i].horizon;
   int best=0;
   while(best+1<int(eta.size())&&eta[best+1][j*2]<=h)best++;
   int goal=max(target,best);
   int due=goal<int(eta.size())?eta[goal][2*j]:INF;
   int flip=goal<int(eta.size())?eta[goal][2*j+1]:INF;
   out<<i<<" "<<best<<" "<<goal<<" "<<due<<" "<<flip;
   if(due<=h+tolerance){
    string p=path(j,0,goal);
    if(int(p.size())!=due)throw runtime_error("wrong duration");
    out<<" "<<p;matched++;
   }
   out<<"\n";
  }
  cerr<<"reported "<<matched<<"/"<<roots.size()<<" "<<memMB()<<" MB "<<now()<<" s\n";
 }
};


