// A restricted stochastic control problem for two-room shelves.
// Inputs are visible kitchen geometry and an offline ensemble trained on public data.
#include "peer24.h"
#include "dense19.h"
#include "motion20.h"
using namespace std;
Peer distanceBank[8];
constexpr int MAXK=1<<22, K=6, BAD=0;
struct Node24{ U key; float prob[K],value,guess; int visits; signed char act; unsigned char use; unsigned short gen; };
struct Arc{ unsigned child[K]; float offset; };
struct Record24{ U key; uint32_t action,count; };
struct Datum24{ U key;uint8_t act,peer;uint16_t t;uint32_t reward; };
struct Outcome {int state; float p;};
int box[MAXK],dir[MAXS],kind,lim,orientation,filterBank;
float rate,disc,risk;
vector<Node24> states;
vector<int> startId,anchor;
string result,prefix;
U swirl(U x){x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;x=(x^(x>>27))*0x94d049bb133111ebull;return x^(x>>31);}
inline bool hollow(int c){return c==12||c==21||c==30||c==39;}
inline bool useful24(int c){return hollow(c)||c==14||c==23||c==41;}
inline int reduce24(const State&z,int i){
 int s=z.s[i],h=z.h[i],c=mate[s];
 if(!orientation)return dir[s];
 // A facing is redundant unless it can interact or is used by a navigation prior.
 int obj=board[c];
 if(obj==1)return dir[s];
 if(obj==2){
    if((h==1&&get(z.items,c)!=1)||(h==3&&useful24(c))||(h==5&&z.p[0]>20&&z.p[1]>20))return s;
    if(z.h[1-i]!=1&&useful24(c))return s;
 }
 if((h==1&&(obj==4||obj==6))||(h==9&&obj==7)||((h==3||h==5)&&obj==8))return s;
 return -1;
}
int freeDir[MAXS];
inline U key24(State z){
 int u=reduce24(z,0);z.s[0]=u>=0?u:freeDir[z.s[0]];
 if(kind==0)z.s[1]=dir[z.s[1]];
 return code(z);
}
inline State state24(U v){
 State z{}; z.items=(v>>34)&0xffffff;
 z.s[0]=(v>>25)&511;z.s[1]=(v>>16)&511;z.h[0]=((v>>13)&7)*2+1;z.h[1]=((v>>10)&7)*2+1;
 z.p[0]=(v>>5)&31;z.p[1]=v&31;return z;
}
inline int spot24(U key){
 int p=swirl(key)&(MAXK-1);
 while(box[p]&&states[box[p]].key!=key)p=(p+1)&(MAXK-1);
 return p;
}
inline int find24(State z){return z.items>0xffffff?0:box[spot24(key24(z))];}
void chance24(const State &z,float*p){
 int use=0;
 if(kind==4){
  for(style=0;style<3;style++){
   if(filterBank&&!(filterBank&(1<<style)))continue;
   int a=intent(z);float eps=style==0?.05f:style==1?.035f:.025f;
   if(a<0)eps+=(1-eps)*(a==-1?.15f:style==2?.1f:.25f);
   p[a<0?4:a]+=1-eps;
   for(int i=0;i<5;i++)p[i]+=.2f*eps;
   use++;
  }
 }else if(kind==3){
  for(int j=0;j<countpg;j++)pgset[j].sample(z,140,1.f,p),use++;
 }else{
  for(int j=0;j<peers;j++){
    if(filterBank&&!(filterBank&(1<<j)))continue;
    ownRole=j&1;
    if(kind==0||kind==5||kind==6){bank[j].sample(z,140,bank[j].tmp,0,p);use++;}
    if(kind==1||kind==5||kind==6){distanceBank[j].sample(z,140,distanceBank[j].tmp,0,p);use++;}
    if(kind==2||kind==6){actors[j].sample(z,j&1,p);use++;}
  }
 }
 ownRole=0;assert(use>0);
 float eps=kind==0||kind==1||kind==5?.041f:kind==6?.030f:kind==3?.011f:0;
 for(int b=0;b<6;b++)p[b]=(1-eps)*p[b]/use+(b<5?.2f*eps:0);
}
inline int include24(State z){
 if(z.items>0xffffff)return 0;
 U key=key24(z);int pos=spot24(key);
 if(box[pos])return box[pos];
 int j=int(states.size()); if(j>=lim)return 0;
 z=state24(key);
 Node24 a={};a.key=key;a.act=-1;
 chance24(z,a.prob);a.guess=a.value=evaluate(z)+.2f;
 states.push_back(a);box[pos]=j;return j;
}
inline int actions24(const State&z,int *as){
 int s=z.s[0],h=z.h[0],n=0;
 auto ok=[&](int c,bool turn){
  if(board[c]==2){
   int obj=get(z.items,c);
   if(h==1)return obj!=1;
   if(obj!=1||z.items>=0x10000)return false;
   if(h==3)return useful24(c)||(z.p[0]<=20&&z.p[1]<=20);
   return h==5 && ((z.p[0]>20&&z.p[1]>20)||z.h[1]==5);
  }
  return valid(z,0,c,turn);
 };
 if(ok(mate[s],false)){as[n++]=5;if(h==9)return n;}
 for(int b=0;b<4;b++){
  int x=nxt[s][b];
  if(x/4!=s/4||(x!=s&&ok(mate[x],true)))as[n++]=b;
 }
 as[n++]=4;return n;
}
void grow(int target,int pass){
 // Heap over unevaluated states. Score by empirical visit counts, disagreement
 // and one-step probability, not by the action of an external teacher.
 using Job=pair<float,int>; priority_queue<Job>heap;
 vector<float>rank(target+10,-1e9);
 vector<unsigned char>seen(target+10,0);
 auto push=[&](int i,float z){if(z>rank[i]&&!seen[i]){rank[i]=z;heap.emplace(z,i);}};
 for(int i=1;i<(int)states.size();i++){
  auto&v=states[i];
  if(v.visits)push(i,logf(.2f+v.visits)+.15f*randf());
 }
 for(int i:startId)push(i,pass==0?3.5f:1.8f);
 while(!heap.empty()&&int(states.size())<target){
  auto [val,i]=heap.top();heap.pop();
  if(seen[i])continue;seen[i]=1;
  auto&v=states[i];State z=state24(v.key);
  int as[6],n=actions24(z,as);
  for(int l=0;l<n;l++){
   int a=as[l];bool guide=a==v.act;
   for(int b=0;b<6;b++){
    float p=v.prob[b];if(p<(guide?.002f:pass==0?.045f:.015f))continue;
    State y=z;int r=dyn(y,a,b);int t=include24(y);if(!t)continue;
    float dv=states[t].guess+r-v.guess;
    float rank0=val-(guide?.23f:.69f)+.38f*logf(p)+2.5f*dv;
    push(t,rank0);
    if(int(states.size())>=target)return;
   }
  }
 }
}
void solve(int nsteps){
 int n=states.size();vector<int>head(n+1);
 vector<Arc>arcs;arcs.reserve(size_t(n)*5);
 vector<float>v(n),next(n);
 for(int i=1;i<n;i++){
  Node24&u=states[i];State z=state24(u.key);
  int moves[6],nm=actions24(z,moves);
  head[i]=arcs.size();v[i]=u.value;
  for(int l=0;l<nm;l++){
   int a=moves[l];Arc arc={};float drop=0;
   for(int b=0;b<6;b++){
    float p=u.prob[b];if(p<.00001f)continue;
    State y=z;int reward=dyn(y,a,b);
    arc.child[b]=find24(y);arc.offset+=p*reward;
    if(!arc.child[b]){
      arc.offset+=disc*p*(evaluate(y)+.2f-risk);
      drop+=p;
    }
   }
   if(drop>.64f&&arc.offset<.2f)continue;
   arc.child[0]|=a<<24;
   arcs.push_back(arc);
  }
 }
 head[n]=arcs.size();
 cout<<" solve "<<n<<" states "<<arcs.size()<<" arcs, memory "<<(arcs.capacity()*sizeof(Arc)+states.capacity()*sizeof(Node24)+sizeof(box)+12*n)/1048576<<"MiB"<<endl;
 for(int t=0;t<nsteps;t++){
  bool last=t==nsteps-1;
  for(int i=1;i<n;i++){
   float best=-10;int act=-1;auto&u=states[i];
   const float*p=u.prob;
   for(int j=head[i];j<head[i+1];j++){
    auto y=arcs[j].child;
    float q=arcs[j].offset+disc*((v[y[0]&0xffffff]*p[0]+v[y[1]]*p[1])+(v[y[2]]*p[2]+v[y[3]]*p[3])+(v[y[4]]*p[4]+v[y[5]]*p[5]));
    if(q>best)best=q,act=y[0]>>24;
   }
   next[i]=act<0?u.guess-risk:best-rate;
   if(last)u.act=act,u.value=next[i];
  }
  v.swap(next);
  if(t%20==19){
   float s=0;for(int i:startId)s+=v[i];
   float b=s/startId.size();
   rate=min(.040f,max(.006f,rate+.002f*b));
   cout<<" "<<t<<" cost "<<rate*400<<" predicted "<<b<<endl;
  }
 }
}
void score24(int episodes,int pass){
 int won=0,stalled=0,steps=0,full=0,partial=0;
 for(int j=1;j<(int)states.size();j++)states[j].visits=states[j].visits/5;
 for(int e=0;e<episodes;e++){
  int id=(!anchor.empty()&&e%8==0)?anchor[gen()%anchor.size()]:startId[gen()%startId.size()];
  State z=state24(states[id].key);
  int count=0;
  for(int t=0;t<400;t++){
   if(!id||states[id].act<0){if(id)states[id].visits+=25;stalled++;break;}
   auto&u=states[id];u.visits++;
   int a=u.act;
   if(e%11==0&&randf()<.035f)a=gen()%5;
   float v=randf();int b=0;while(b<5&&v>u.prob[b])v-=u.prob[b++];
   int nw=dyn(z,a,b);won+=nw;steps++;count+=nw;
   if(t==399)full++,partial+=count;
   id=pass<4?include24(z):find24(z);
  }
 }
 cout<<"pass "<<pass<<" n "<<states.size()<<" complete "<<full<<" total "<<steps<<" rate "<<400.f*won/max(steps,1)<<" exact "<<float(partial)/max(full,1)<<endl;
}
void store24(){
 vector<Record24>out;
 for(int i=1;i<(int)states.size();i++){
  auto&v=states[i];if(v.act<0)continue;
  if(v.visits||v.key<(U(1)<<34)||v.use)out.push_back({v.key,unsigned(v.act),unsigned(v.visits)});
 }
 sort(out.begin(),out.end(),[](auto&a,auto&b){return a.key<b.key;});
 ofstream f(result+".data",ios::binary);f.write((char*)out.data(),out.size()*sizeof(Record24));
 cout<<"written "<<out.size()<<endl;
}
#include "end24.h"
int main(int argc,char**argv){
 ios::sync_with_stdio(false);cin.tie(nullptr);
 assert(argc>=7);
 prefix=argv[1];result=argv[2];kind=atoi(argv[3]);lim=atoi(argv[4]);orientation=atoi(argv[5]);filterBank=atoi(argv[6]);
 rate=(argc>7?atof(argv[7]):kind==3?4.f:kind==4?10.8f:7.4f)/400.f;
 disc=argc>8?atof(argv[8]):.995f;risk=argc>9?atof(argv[9]):.30f;
 assert(lim<=2500000);
 ifstream input(prefix+".text");assert(input.good());cin.rdbuf(input.rdbuf());
 int count;cin>>count;clearBoard();prepare();cin>>peers;
 for(int j=0;j<peers;j++)bank[j].load(cin);
 for(int j=0;j<peers;j++)distanceBank[j].load(cin),distanceBank[j].useDistance=true;
 ifstream nn(prefix+".bin",ios::binary);nn.read((char*)actors,sizeof(Motion)*peers);assert(nn.good());
 assert(kind==0||kind==2); for(int j=0;j<peers;j++){actors[j].noise=.042f;actors[j].temp=1.f;}gen.seed(129851+kind*1109);
 for(int c:floor_){
  int face=-1;
  for(int j=4*c;j<4*(c+1);j++)if(board[mate[j]]==1&&face<0)face=j;
  assert(face>=0);
  for(int j=4*c;j<4*(c+1);j++)freeDir[j]=face,dir[j]=(board[mate[j]]==1?face:j);
 }
 states.reserve(lim+1);states.push_back(Node24{});
 for(auto[p,q]:starts)startId.push_back(include24(State{0,{uint16_t(p),uint16_t(q)},{1,1},{23,23}}));
 // Main mass is seeded from independently collected rollout states.
 vector<string> prior={"macro9_1","motion9_3","actor9_2","cool9_0"};
 int idx=kind==3?2:kind==4?3:kind==2?1:0;
 string dir="";
 for(auto n:prior){
  ifstream f(dir+n+".demo",ios::binary);Datum24 d;assert(f.good());
  while(f.read((char*)&d,sizeof d)){
   if(n!=prior[idx]&&gen()%7)continue;
   int j=include24(state24(d.key));if(!j)continue;
   states[j].visits++;if(d.t%18==0)anchor.push_back(j);
  }
 }
 ifstream f(dir+prior[idx]+".data",ios::binary);Record24 d;
 while(f.read((char*)&d,sizeof d)){
  if(d.key>>57||d.count<3)continue;
  int j=include24(state24(d.key));if(!j)continue;
  states[j].visits+=min(90u,d.count);states[j].act=d.action;
 }
 cout<<"seeded "<<states.size()<<" "<<peers<<endl;
 for(int p=0;p<4;p++){
  int end=max(int(states.size()),lim*(p==0?40:p==1?63:p==2?83:100)/100);
  grow(end,p);
  solve(p==3?124:72);
  score24(p==3?7500:2800,p);
 }
 store24();
 if(argc>10)finish24(atoi(argv[10]));
}


