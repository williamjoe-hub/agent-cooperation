// Offline event graph. An item may cross one or two designated counters in order.
#pragma once
#include "motion.hpp"
constexpr int MAXS=25;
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
 struct Bank {
   U word=0;
   int counts[4]={},occupation=0,optional=0,value=0;
   int step[MAXS][4];
   vector<int> dest[10];
 };
 vector<Bank> bank;
 int primary=25,extras=3,maxStore[4]={},held=5;
 int travel[WIDTH][WIDTH]={},walk[WIDTH][2][2]={};
 struct Rest {int lower[4][2];};
 vector<Rest> rests;
 static int opt(const char*name,int def){
    char*s=getenv(name);return s?atoi(s):def;
 }

 const char *pref=nullptr;
 int prefN=0,altLoad=2,allFood=4,altHand=4;
 inline bool spill(int j,int h)const{
    return j>=primary||(j<prefN&&pref[j]!='0'&&pref[j]-'0'!=h);
 }
 bool valid(U bits){
   int kind[4]={}; int n=0,e=0;
   for(U s=bits;s;s&=s-1){
     int j=first(s)/2; int h=(s>>(2*j))&3;
     s|=(U(1)<<(2*j)); s&=~(U(2)<<(2*j));
     n++;e+=spill(j,h);kind[h]++;
   }
   return n<=ownedLimit&&e<=extras&&(e==0||n<=altLoad)&&kind[1]<=maxStore[1]&&kind[2]<=maxStore[2]&&kind[3]<=maxStore[3];
 }
 void form(){
   primary=opt("BANK_CORE",25);extras=opt("BANK_FREE",3);
   maxStore[1]=opt("BANK_FOOD",3);maxStore[2]=opt("BANK_DISH",3);maxStore[3]=opt("BANK_MEAL",3);
   held=opt("BANK_HELD",5);
   pref=getenv("BANK_PREF");prefN=pref?strlen(pref):0;
   allFood=opt("BANK_RAWLIMIT",4);altHand=opt("BANK_ALTHAND",4);altLoad=opt("BANK_ALT",3);
   unordered_map<U,int> ids;
   ids.emplace(U(0),0);bank.emplace_back();
   for(int i=0;i<int(bank.size());i++){
      Bank tmp;
      U w=tmp.word=bank[i].word;
      for(int j=0;j<S;j++){
        int h=(w>>(j*2))&3;
        if(h){
           tmp.occupation++;tmp.optional+=spill(j,h);tmp.counts[h]++;
           tmp.value+=(h==3?23:0)+2*stages[j][h];
        }
        for(int x=0;x<=3;x++){
          tmp.step[j][x]=-1;
          if((!x&&!h)||(x&&h)||(x&&!stages[j][x]))continue;
          U b=w^(U(h+x)<<(2*j));
          if(!valid(b))continue;
          auto it=ids.emplace(b,int(bank.size()));
          if(it.second){
             if(bank.size()>=200000)throw runtime_error("bank capacity");
             bank.emplace_back();bank.back().word=b;
          }
          tmp.step[j][x]=it.first->second;
        }
      }
      for(int a=0;a<=9;a++)for(int y:dest[a]){
          if(at[y]>=5){
             int j=at[y]-5,h=(w>>(2*j))&3;
             if(tmp.step[j][item(a)]<0)continue;
             if(!a&&!(take[y]&(1<<h)))continue;
          }
          tmp.dest[a].push_back(y);
      }
      bank[i]=move(tmp);
   }
   cerr<<"bank "<<bank.size()<<" max "<<ownedLimit<<" core "<<primary<<" extra "<<extras<<" held "<<held<<"\n";
   for(int i=0;i<P;i++)for(int j=0;j<P;j++)travel[i][j]=(i==j?0:90);
   for(int i=0;i<P;i++)for(auto e:moves[i])travel[i][e.pos]=min(travel[i][e.pos],1);
   for(int k=0;k<P;k++)for(int i=0;i<P;i++)for(int j=0;j<P;j++)
      travel[i][j]=min(travel[i][j],travel[i][k]+travel[k][j]);
   for(int s=0;s<P;s++)for(int p=0;p<2;p++){
      int first=99,direct=99;
      for(int y=0;y<F;y++)if(at[y]==p+3){
         direct=min(direct,1+travel[s][y]);
         for(int t=0;t<F;t++)if(at[t]==1||(at[t]>=5&&(take[t]&4)))
            first=min(first,2+travel[s][t]+travel[t][y]);
      }
      walk[s][p][0]=first;walk[s][p][1]=min(first,direct);
   }
 }
 inline void normalize(Code&z){
    if(z.v>20&&z.w>20)return;
    while(rests.size()<=V(z.frame)){
       auto k=frames[rests.size()].key;Rest r;
       for(int m=0;m<4;m++)for(int p=0;p<2;p++){
          int bound=walk[k.x][p][m&1];
          for(U s=k.post;s;s&=s-1)bound=min(bound,walk[first(s)][p][m>>1]);
          for(U s=k.pre;s;s&=s-1)bound=min(bound,walk[first(s)][p][m>>1]-1);
          r.lower[m][p]=bound;
       }
       rests.push_back(r);
    }
    auto d=rests[z.frame].lower[(item(z.a)==2)+2*(item(z.b)==2)];
    if(z.v<=20&&z.v<=d[0])z.v=0;
    if(z.w<=20&&z.w<=d[1])z.w=0;
 }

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
  form();
  int n;f>>n;
  for(int i=0;i<n;i++){
   int x,y,a,b,v,w,horizon,target;V shelves;
   f>>x>>y>>a>>b>>v>>w>>shelves>>horizon>>target;
   if(!f||x<0||x>=P||y<0||y>=P||v>23||w>23)throw runtime_error("query");
   if(shelves&&opt("BANK_RAW",0)){
      int match=-1;
      for(int j=0;j<int(bank.size());j++)if(bank[j].word==shelves){match=j;break;}
      if(match<0)throw runtime_error("unavailable initial stock");
      shelves=match;
   }
   roots.push_back({{frame(x,bit(y)),a,b,v,w,shelves},horizon,target});
  }
  cerr<<"read "<<n<<" queries, "<<S<<" shelves\n";
 }
 inline int quality(Code z)const{
  int q=(min(3,23-z.v)+min(3,23-z.w))*6+credit(z.a)+credit(z.b);
  return q+bank[z.shelves].value;
 }
 struct Tentative { Code z; int d,reward,flip; };
 int gap=50;
 template<class E>
 void each(Code z,E emit){
  Tentative pending[384];
  int n=0;
  int best[2]={90,90};
  auto collect=[&](Code u,int d,int reward,int flip){
   if(bank[u.shelves].occupation<=bank[z.shelves].occupation)
    best[flip]=min(best[flip],d);
   if(n>=384)throw runtime_error("candidate count");
   pending[n++]={u,d,reward,flip};
  };
  int lh=item(z.a),rh=item(z.b);

  const auto&stk=bank[z.shelves];
  int food=(lh==1)+(rh==1)+stk.counts[1],plates=(lh==2)+(rh==2)+stk.counts[2];
  int occupied=stk.occupation;
  int heat=(z.v<=20)+(numberPots==2&&z.w<=20);
  int need=max(0,z.v-20)+(numberPots==2?max(0,z.w-20):0);
  bool addOnion=(food<allFood)&&(food<need||(heat&&food<maxFood));
  bool addPlate=plates<maxDishes&&(heat>plates||(plates==0&&min(z.v,z.w)<=early)||(early>=23));
  for(int f=0;f<2;f++){
   int a=f?z.b:z.a,b=f?z.a:z.b;
   int h=item(a);
   for(int y:stk.dest[a]){
    int s=at[y],hold=0,required=0,pot=-1,reward=0;
    V pile=z.shelves;
    if(s<=1&&occupied+(b!=0)>=(stk.optional?altHand:held))continue;

    if(s==0){if(!addOnion)continue;hold=1;}
    else if(s==1){if(!addPlate)continue;hold=2;}
    else if(s==2){reward=1;}
    else if(s<5){
     int old=s==3?z.v:z.w;
     if(h==1){if(old<=20)continue;pot=old-1;}
     else{if(old>20)continue;required=old;hold=3;pot=23;}
    }else{

     int j=s-5;
     pile=stk.step[j][h]; if(h&&bank[pile].optional&&occupied+(b!=0)+1>altHand)continue;
     if(!h){
       int stored=(stk.word>>(2*j))&3;
       hold=stored+3*stages[j][stored];
     }
    }
    visits(z.frame,f,y,required,lag,[&](int q,int d){
     int u=(s==3?pot:decrement(z.v,d)),v=(s==4?pot:decrement(z.w,d));
     Code next{q,hold,b,u,v,pile};
     normalize(next);collect(next,d,reward,f);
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
 vector<vector<uint8_t>> routes;
 bool capture=false;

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
    limitMB(1780);
   }
   ptr.push_back(edges.size());
   Code z=Code::unpack(index.key[i]);
   int level=quality(z);
   rank.push_back(level);
   each(z,[&](Code u,int d,int reward,int flip){
    if(!reward&&quality(u)<=level)throw runtime_error("non-monotone event");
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
  vector<Rest>().swap(rests);
  vector<Bank>().swap(bank);
  vector<Choice>().swap(choices);
  numbers.clear();numbers.rehash(0);
 }
 void cost(int cap){
  int n=index.size();

  capture=opt("BANK_PATH",1)!=0;
  vector<uint16_t> a(2*n,0), b(2*n,INF);
  routes.emplace_back();eta.emplace_back(2*roots.size(),0);
  for(int remaining=1;remaining<=cap;remaining++){
   if(memMB()+2*n/1048576>1930)throw runtime_error("dp memory guard");
   routes.emplace_back(capture?2*n:0);
   auto cur=b.data(),prev=a.data();auto route=routes.back().data();
   int peak=INF;
   for(V i:seq){
    int left=INF,right=INF,li=0,ri=0;
    for(V j=ptr[i];j<ptr[i+1];j++){
     V e=edges[j];int duration=Arc::d(e);
     auto tail=(Arc::reward(e)?prev:cur)+(Arc::to(e)<<1);
     int r=Arc::flip(e);
     if(duration+tail[r]<left){left=duration+tail[r];li=j-ptr[i];}
     if(duration&&duration+tail[1-r]<right){right=duration+tail[1-r];ri=j-ptr[i];}
    }
    cur[2*i]=left;cur[2*i+1]=right;
    if(capture){
       if((li|ri)>255)throw runtime_error("arc degree");
       route[2*i]=li;route[2*i+1]=ri;
    }
    peak=min(peak,min(left,right));
   }
   eta.emplace_back(2*roots.size(),INF);
   for(V i=0;i<roots.size();i++)for(int d=0;d<2;d++)eta.back()[2*i+d]=cur[2*origin[i]+d];
   if(remaining%4==0||remaining==cap)
    cerr<<"n "<<remaining<<" min "<<peak<<" elapsed "<<now()<<" private "<<memMB()<<"\n";
   swap(a,b);
   if(peak>420)break;
  }
 }
 string path(int start,int r,int n)const{
  vector<Segment> trace;
  int i=start;
  while(n>0){
   bool good=false;
   {
    V e=edges[ptr[i]+routes[n][2*i+r]],k=Arc::to(e);
    int d=Arc::d(e),flip=Arc::flip(e);
    trace.push_back({Code::unpack(index.key[i]).frame,Code::unpack(index.key[k]).frame,d,flip});
    r^=flip;i=k;n-=Arc::reward(e);good=true;
   }
   if(!good||trace.size()>1200)throw runtime_error("no continuation");
  }
  return reconstruct(trace,0);
 }
 void report(ostream&out,int tolerance){
  int matched=0;
  for(int i=0;i<int(roots.size());i++){
   int j=i,target=roots[i].target,h=roots[i].horizon;
   int best=0;
   while(best+1<int(eta.size())&&eta[best+1][j*2]<=h)best++;
   int goal=max(target,best);
   int due=goal<int(eta.size())?eta[goal][2*j]:INF;
   int flip=goal<int(eta.size())?eta[goal][2*j+1]:INF;
   out<<i<<" "<<best<<" "<<goal<<" "<<due<<" "<<flip;
   if(capture&&due<=h+tolerance){
    string p=path(origin[i],0,goal);
    if(int(p.size())!=due)throw runtime_error("wrong duration");
    out<<" "<<p;matched++;
   }
   out<<"\n";
  }
  cerr<<"reported "<<matched<<"/"<<roots.size()<<" "<<memMB()<<" MB "<<now()<<" s\n";
 }
};

