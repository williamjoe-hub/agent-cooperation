// Optional high-coverage offline solver. Keep only a local arc id
// for internal states after each order-count layer.
#include "events.hpp"
struct Compact:StateGraph{
 vector<vector<uint8_t>> action;
 vector<vector<uint16_t>> result;
 void compute(int cap){
  int n=index.size();
  vector<uint16_t>prev(2*n,0),cur(2*n,INF);
  action.emplace_back();
  result.emplace_back(origin.size()*2,0);
  for(int layer=1;layer<=cap;layer++){
   if(memMB()+2LL*n/1048576>1040)throw runtime_error("policy memory guard");
   action.emplace_back(n*2,255);
   auto &policy=action.back();
   int best=INF;
   for(V i:seq){
    int low=INF,high=INF;
    V a=255,b=255;
    for(V j=ptr[i];j<ptr[i+1];j++){
     auto e=edges[j];int d=Arc::d(e);
     auto t=(Arc::reward(e)?prev.data():cur.data())+Arc::to(e)*2;
     int rev=Arc::flip(e);
     if(low>d+t[rev]){low=d+t[rev];a=j-ptr[i];}
     if(d&&high>d+t[rev^1]){high=d+t[rev^1];b=j-ptr[i];}
    }
    if(a>255||b>255)throw runtime_error("arc count");
    policy[i*2]=uint8_t(a);policy[i*2+1]=uint8_t(b);
    cur[i*2]=low;cur[i*2+1]=high;
    best=min(best,min(low,high));
   }
   result.emplace_back();
   for(V i:origin){
    result.back().push_back(cur[2*i]);
    result.back().push_back(cur[2*i+1]);
   }
   cur.swap(prev);
   cerr<<"layer "<<layer<<" best "<<best<<" mem "<<memMB()<<" elapsed "<<now()<<"\n";
   if(best>420)break;
  }
 }
 string route(int i,int r,int goal){
  vector<Segment> trace;
  while(goal>0){
   auto j=action[goal][2*i+r];
   if(j==255||trace.size()>1400)throw runtime_error("incomplete action trace");
   auto e=edges[ptr[i]+j];V k=Arc::to(e);
   trace.push_back({Code::unpack(index.key[i]).frame,Code::unpack(index.key[k]).frame,Arc::d(e),Arc::flip(e)});
   i=k;r^=Arc::flip(e);goal-=Arc::reward(e);
  }
  return reconstruct(trace,0);
 }
 void print(ostream&out,int tolerance){
  for(int i=0;i<int(roots.size());i++){
   int h=roots[i].horizon,goal=roots[i].target,best=0;
   while(best+1<int(result.size())&&result[best+1][i*2]<=h)best++;
   goal=max(goal,best);
   int d=goal<int(result.size())?result[goal][i*2]:INF;
   int flip=goal<int(result.size())?result[goal][i*2+1]:INF;
   out<<i<<" "<<best<<" "<<goal<<" "<<d<<" "<<flip;
   if(d<=h+tolerance){
    string s=route(origin[i],0,goal);
    if(int(s.size())!=d)throw runtime_error("route length");
    out<<" "<<s;
   }
   out<<"\n";
  }
  cerr<<"reported "<<roots.size()<<" roots mem "<<memMB()<<" elapsed "<<now()<<"\n";
 }
};
int main(int argc,char**argv){
 SetPriorityClass(GetCurrentProcess(),BELOW_NORMAL_PRIORITY_CLASS);
 try{
  if(argc<5)throw runtime_error("usage small input output nodecap orders [tolerance]");
  auto g=make_unique<Compact>();now();
  ifstream f(argv[1]);if(!f)throw runtime_error("input");
  g->read(f);int n=atoi(argv[3]);
  g->init(n,min(114000000,n*11));
  g->build();g->prepare();
  vector<uint8_t>().swap(g->rank);
  g->compute(atoi(argv[4]));
  ofstream out(argv[2]);g->print(out,argc>5?atoi(argv[5]):10);
 }catch(exception const&e){cerr<<e.what()<<"\n";return 2;}
 return 0;
}

