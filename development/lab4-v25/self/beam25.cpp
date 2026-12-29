// Offline search with material-progress priorities and exact finite-horizon
// optimization on the retained subgraph. No executable ships in the agent.
#include "events.hpp"
#include <cmath>
#include <map>

struct Guided:StateGraph{
 int beta=900;
 double shelfWeight=1.0;
 double heatWeight=1.0;
 int mode=0;
 int potential(Code z) const{
  double value=0;
  int active=0;
  for(int v:{z.v,z.w}){
   if(v>20)value+=6*(23-v);
   else{value+=18+0.105*(10-v)*heatWeight;active++;}
  }
  int plates=0;
  for(int t:{z.a,z.b}){
   if(!t)continue;
   int h=item(t);
   if(h==2)plates++;
   value+=(h==3?24:(h==1?3.3:3.0));
   if(stage(t))value+=1.6+0.9*(stage(t)-1);
  }
  for(V s=z.shelves;s;){
   int j=__builtin_ctz(s)/2;
   int h=(s>>(j*2))&3;s^=h<<(j*2);
   if(h==2)plates++;
   value+=(h==3?24.:0.)+(h==3?.6:3.1)*shelfWeight;
   if(stages[j][h]>=2)value+=1.3*shelfWeight;
  }
  value-=max(0,plates-active)*(mode==1?.6:1.6);
  return int(round(beta*value/27));
 }
 void select(){
  const int bound=index.cap;
  V cacheSize=1<<20;
  while(cacheSize<min(16000000,bound*4))cacheSize*=2;
  vector<V> offer(cacheSize,0);
  map<int,vector<U>> queue;
  size_t queued=0;
  auto submit=[&](Code z,int v){
   U key=z.packed();
   if(index.find(key)!=UINT32_MAX)return;
   int metric=v-potential(z);
   if(metric<-30000||metric>30000)return;
   U h=mix(key);
   V stamp=V(h>>32)&0xffff0000;
   V &cell=offer[V(h)&(cacheSize-1)];
   if((cell&0xffff0000)==stamp && (int(cell&65535)-32768)<=metric&&cell)return;
   cell=stamp|(metric+32768);
   queue[metric].push_back(key);
   queued++;
  };
  vector<int> scores;
  for(auto const&r:roots){
   int j=index.add(r.start.packed());
   if(j==int(scores.size()))scores.push_back(potential(r.start));
   origin.push_back(j);
  }
  for(int i=0;i<index.size();i++){
   if((i&131071)==0){
    cerr<<"beam "<<i<<" queued "<<queued<<" priority "<<(queue.empty()?0:queue.begin()->first)<<" frames "<<frames.size()<<" choices "<<choices.size()<<" private "<<memMB()<<" t "<<now()<<"\n";
    limitMB(890);
   }
   Code z=Code::unpack(index.key[i]);
   int v=scores[i];
   each(z,[&](Code u,int d,int reward,int flip){submit(u,v+32*d-reward*beta);});
   if(i+1<index.size())continue;
   if(index.size()==bound||queued>18000000)break;
   while(!queue.empty()){
    auto it=queue.begin();
    int metric=it->first;
    U key=it->second.back();it->second.pop_back();
    if(it->second.empty())queue.erase(it);
    --queued;
    if(index.find(key)!=UINT32_MAX)continue;
    index.add(key);
    scores.push_back(metric+potential(Code::unpack(key)));
    break;
   }
  }
  cerr<<"selected "<<index.size()<<" states "<<queued<<" remaining "<<memMB()<<" MB "<<now()<<" s\n";
 }
 void build(){
  select();
  for(int i=0;i<index.size();i++){
   ptr.push_back(edges.size());
   Code z=Code::unpack(index.key[i]);
   int level=quality(z);
   rank.push_back(level);
   each(z,[&](Code u,int d,int reward,int flip){
    V j=index.find(u.packed());
    if(j==UINT32_MAX)return;
    if(!reward&&quality(u)<=level)throw runtime_error("non-monotone event");
    if(edges.size()>=edgecap)throw overflow_error("edge capacity");
    edges.push_back(Arc::pack(j,d,reward,flip));
   });
  }
  order();
  cerr<<"done "<<index.size()<<" states "<<edges.size()<<" arcs "<<frames.size()<<" frames "<<memMB()<<" MB "<<now()<<"s\n";
 }
};

int main(int argc,char**argv){
 SetPriorityClass(GetCurrentProcess(),BELOW_NORMAL_PRIORITY_CLASS);
 try{
  if(argc<7)throw runtime_error("beam input output nodecap target tolerance beta [shelf heat mode]");
  auto g=make_unique<Guided>();now();
  ifstream f(argv[1]);if(!f)throw runtime_error("input");
  g->read(f);
  int n=atoi(argv[3]);g->init(n,min(67000000,n*13));
  g->beta=int(round(32*atof(argv[6])));
  if(argc>7)g->shelfWeight=atof(argv[7]);
  if(argc>8)g->heatWeight=atof(argv[8]);
  if(argc>9)g->mode=atoi(argv[9]);
  g->build();g->prepare();
  g->cost(atoi(argv[4]));
  ofstream out(argv[2]);
  g->report(out,atoi(argv[5]));
 }catch(exception const&e){cerr<<e.what()<<"\n";return 2;}
 return 0;
}

