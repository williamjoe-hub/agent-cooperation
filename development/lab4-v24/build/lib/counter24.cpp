// Offline one-sided trajectory improvement with a public teammate model.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main oldmain
#include "search.cpp"
#undef main
#pragma GCC diagnostic pop
#include <unordered_map>
#include <fstream>
#include <tuple>

struct Entry{ int distance, action; };
Entry gcost[MAXS][MAXC];
vector<int> counters,bridges;
int ownRole,style,seed,capWidth,depth,mode;
int minX[MAXC];
bool useful[MAXC];
using ll=long long;
mt19937 gen;
float randf(){return float(gen()>>8)/float(1<<24);}
void initGreedy(){
 for(int c=0;c<W*H;c++){
   if(board[c]==2&&!faces[c].empty()){
    counters.push_back(c); bool L=false,R=false;
    for(int s:faces[c]){if(feeder[s])L=true;else R=true;}
    if(L&&R)bridges.push_back(c);
    for(int p:pots)for(int o:onions)
     if((cost[o][c]+cost[c][p]<=cost[o][p]+4&&cost[c][p]<=4)||cost[o][c]+cost[c][p]+1<cost[o][p]) useful[c]=true;
    if(L&&R)useful[c]=true;
   }
   minX[c]=INF;for(int x:goals)minX[c]=min(minX[c],cost[c][x]);
 }
 for(int c:floor_){
  int d[MAXC],a[MAXC];fill(d,d+MAXC,999);
  vector<int> Q={c};d[c]=0;a[c]=4;
  for(int l=0;l<(int)Q.size();l++){
    int u=Q[l];
    for(int m=0;m<4;m++){int v=u+D[m];
     if(board[v]==1&&d[v]>d[u]+1){d[v]=d[u]+1;a[v]=l?a[u]:m;Q.push_back(v);}
    }
  }
  for(int k=0;k<4;k++)for(int x=0;x<W*H;x++){
    Entry& r=gcost[c*4+k][x];r={4000,-1};
    if(faces[x].empty())continue;
    for(int m=0;m<4;m++){
      int v=x-D[m];
      if(v<0 || v>=W*H || d[v]==999)continue;
      int delta=d[v]*10+(k!=m);
      if(delta<r.distance)r={delta,d[v]?a[v]:k==m?5:m};
    }
  }
 }
}
inline int get(uint32_t it,int c){
 while(it){if(int((it&255)%82)==c)return (it&255)>=164?9:(it&255)>=82?5:3;it>>=8;}
 return 1;
}
inline void putItem(uint32_t&its,int c,int h){
 int pos=0;uint32_t result=0;
 for(;its;its>>=8){
  int val=its&255,at=val%82;
  if(h!=1 && c<at){result|=uint32_t(c+(h==5?82:h==9?164:0))<<pos;pos+=8;h=1;}
  if(at!=c){result|=uint32_t(val)<<pos;pos+=8;}
 }
 if(h!=1)result|=uint32_t(c+(h==5?82:h==9?164:0))<<pos;
 its=result;
}
// Negative predictions distinguish "no target" from a blocked path.
inline int intent(const State&z){
 int s=z.s[1],h=z.h[1],best=999,choice=999,a=-1;
 auto add=[&](int x,int bonus){
   Entry e=gcost[s][x]; int d=e.distance+bonus;
   if(d<best||(d==best&&x<choice)){best=d;choice=x;a=e.action;}
 };
 bool need=false,cook=false;
 for(int j=0;j<np;j++)(z.p[j]>20?need:cook)=true;
 if(h==9){for(int x:goals)add(x,0);}
 else if(h==3||h==5){
   for(int j=0;j<np;j++){
    int t=z.p[j];
    if(h==3&&t>20)add(pots[j],0);
    if(h==5&&t<=20)add(pots[j],t*(style==2?1:2));
   }
   if(feeder[s]||!(h==3?need:cook))for(int c:(feeder[s]?bridges:counters))if(get(z.items,c)==1)add(c,0);
 }else{
   bool pl=cook&&z.h[0]!=5;int count=0,platesHere=0;
   for(uint32_t it=z.items;it;it>>=8){
    int c=(it&255)%82;
    if((it&255)>=164){add(c,-120);continue;}if((it&255)>=82){platesHere++;if(pl&&!feeder[s])add(c,style==1?-80:-40);}
    else {count++;if(need&&!feeder[s])add(c,0);}
   }
   if(pl&&(!feeder[s]||!platesHere))for(int x:plates)add(x,style==1?-70:-30);
   if(need&&(!feeder[s]||count<2))for(int x:onions)add(x,10);
 }
 if(a>=0&&a<4&&nxt[s][a]/4==z.s[0]/4)return -2;
 return a;
}
inline int handoff(State&z,int i){
 int c=mate[z.s[i]];auto&h=z.h[i];
 if(board[c]==2){
  int ground=get(z.items,c);
  if(h==1&&ground!=1){h=ground;putItem(z.items,c,1);}
  else if(h!=1&&ground==1&&z.items<0x1000000u){putItem(z.items,c,h);h=1;}
  return 0;
 }
 return interact(z,i);
}
inline int dyn(State&z,int a,int b){
 int x=nxt[z.s[0]][a],y=nxt[z.s[1]][b];
 if(x/4==y/4||(x/4==z.s[1]/4&&y/4==z.s[0]/4)){
    x=z.s[0]/4*4+x%4;y=z.s[1]/4*4+y%4;
 }
 int r=0;
 if(b==5&&ownRole==1)r+=handoff(z,1);
 if(a==5)r+=handoff(z,0);
 if(b==5&&!ownRole)r+=handoff(z,1);
 z.s[0]=x;z.s[1]=y;
 for(int j=0;j<np;j++)if(z.p[j]&&z.p[j]<=20)z.p[j]--;
 return r;
}
inline int avail(const State&z,int*as){
 int s=z.s[0],n=0,h=z.h[0],c=mate[s];
 bool need= z.p[0]>20||(np>1&&z.p[1]>20);
 bool busy= z.p[0]<=20||(np>1&&z.p[1]<=20);
 if(board[c]==2){
  if(h==1&&get(z.items,c)!=1)as[n++]=5;
  if((h==3||h==5)&&get(z.items,c)==1&&z.items<0x10000u&&
    ((feeder[s]&&useful[c])||(!relay&&(useful[c]||!(h==3?need:busy)))))as[n++]=5;
 }else if(valid(z,0,c))as[n++]=5;
 for(int a=0;a<4;a++){
  int v=nxt[s][a];int t=mate[v];
  if(v/4!=s/4 || (v!=s&&((board[t]==2&&(get(z.items,t)!=1||h==3||h==5))||valid(z,0,t,true))))as[n++]=a;
 }
 as[n++]=4;
 return n;
}
float fillGain=.17,cookGain=.15,plateGain=.13,distGain=.012,stockGain=.06;
inline float evaluate(const State&z){
 int need=0,busy=0,eta=50,cnt=0;
 float v=0;
 for(int j=0;j<np;j++){
   int t=z.p[j];
   if(t>20){need+=t-20;v+=(23-t)*fillGain;}
   else {++busy;eta=min(eta,t);v+=3*fillGain+cookGain*(20-t)*.05f;}
 }
 int nPl=0,nO=0;
 int dO[2]={nearO[z.s[0]],nearO[z.s[1]]},dB[2]={nearB[z.s[0]],nearB[z.s[1]]};
 for(uint32_t it=z.items;it;it>>=8){
  int c=(it&255)%82;
  if((it&255)>=164){v+=.77f;continue;}if((it&255)>=82){nPl++;v+=stockGain*.6f;}else{nO++;v+=stockGain-.004f*min(gap[c],12);}
  for(int i=0;i<2;i++)if(!feeder[z.s[i]]){int &d=(it&255)>=82?dB[i]:dO[i];d=min(d,reach[c][z.s[i]]);}
  cnt++;
 }
 int has=(z.h[0]==5)+(z.h[1]==5);
 for(int i=0;i<2;i++){
    int s=z.s[i],h=z.h[i];
    int d=50;
    if(h==9)v+=.975f-distGain*nearX[s];
    else if(h==5){
      ++nPl;
      if(feeder[s])v+=stockGain*.8f-distGain*.35f*nearR[s];
      else{
        for(int j=0;j<np;j++)if(z.p[j]<=20)d=min(d,max(reach[pots[j]][s],int(z.p[j])+1));
        v+=plateGain-distGain*(.42f*min(d,20)+.32f*nearP[s]);
      }
    }else if(h==3){
      ++nO;
      if(feeder[s])v+=stockGain*.9f-distGain*.55f*nearR[s];
      else{
       for(int j=0;j<np;j++)if(z.p[j]>20)d=min(d,reach[pots[j]][s]+int(z.p[j])-21);
       v+=fillGain-.018f-distGain*min(14,d==50?nearP[s]+3:d);
      }
    }else{
      d=dO[i];
      if(busy>has)d=min(d,dB[i]+eta/8);
      if(!need)d=min(d,dB[i]);
      if(d==50)d=nearR[s]+2;
      v-=distGain*.72f*min(d,13);
    }
 }
 v-=.084f*max(0,nO-max(need,1))+.085f*max(0,nPl-busy)+.035f*max(0,nPl-1);
 return v;
}
inline U code(const State&z){
 return (U(z.items)<<34) | (U(z.s[0])<<25)|(U(z.s[1])<<16)|
   (U(z.h[0]>>1)<<13)|(U(z.h[1]>>1)<<10)| (U(z.p[0])<<5)|z.p[1];
}
struct Visit{U id; int reward,epoch;};
vector<Visit> seen(1<<19);
int epoch=0;
long long steps=0;
vector<int> plan(State start,int width,int depth){
 vector<Node> beam(1),buf;vector<vector<Link>> back;
 beam[0].z=start;
 ++epoch;
 for(int t=0;t<depth;t++){
  buf.clear();
  for(int k=0;k<(int)beam.size();k++){
   Node par=beam[k]; int as[6],n=avail(par.z,as),b=max(0,intent(par.z));
   if(!b&&intent(par.z)<0)b=4;
   for(int l=0;l<n;l++){
    int a=as[l];Node child=par;
    child.reward+=dyn(child.z,a,b);
    if(child.z.items>=0x1000000u)continue;
    U key=code(child.z);
    Visit& r=seen[hash64(key)&(seen.size()-1)];
    if(r.epoch==epoch&&r.id==key&&r.reward>=child.reward)continue;
    r={key,child.reward,epoch};
    child.area+=child.reward;child.from=k;child.acts=a;
    float v=evaluate(child.z);
    child.rank=child.reward+v+child.area*.0008f;
    if(t==depth-1)child.rank=child.reward+v*.72f+child.area*.0010f;
    buf.push_back(child);
   }
  }
  steps+=buf.size();
  if(buf.empty())break;
  if(buf.size()>size_t(width)){
    nth_element(buf.begin(),buf.begin()+width,buf.end(),[](const Node&l,const Node&r){return l.rank>r.rank;});buf.resize(width);
  }
  back.emplace_back();for(const Node&c:buf)back.back().push_back({c.from,c.acts});
  beam.swap(buf);
 }
 vector<int> path;
 int k=int(max_element(beam.begin(),beam.end(),[](const Node&l,const Node&r){return l.rank<r.rank;})-beam.begin());
 for(int h=int(back.size())-1;h>=0;h--){path.push_back(back[h][k].acts);k=back[h][k].from;}
 reverse(path.begin(),path.end());
 return path;
}
#ifndef REACTION_LIB
int main(){
 setup();initGreedy();int n;
 cin>>capWidth>>depth>>style>>n>>mode;
 for(int e=0;e<n;e++){
  int x,y;cin>>x>>y>>ownRole>>seed;gen.seed(seed);
  State z{0,{(uint16_t)x,(uint16_t)y},{1,1},{23,23}};
  int score=0,searches=0;State expected=z;
  vector<int> path;int ptr=0;
  string out;
  for(int t=0;t<400;t++){
   if(z.items>=0x1000000u)break;
   if(ptr>=int(path.size())||code(z)!=code(expected)){
    path=plan(z,capWidth,min(depth,400-t));searches++;ptr=0;
   }
   int a=ptr<int(path.size())?path[ptr++]:4;
   int b=intent(z);
   expected=z;dyn(expected,a,b<0?4:b);
   if(mode&&randf()<(style==0?.05f:style==1?.035f:.025f))b=gen()%5;
   else if(b<0)b=mode&&randf()<(b==-1?.15f:style==2?.1f:.25f)?gen()%5:4;
   score+=dyn(z,a,b);
   out+=char(48+a);out+=char(48+b);
  }
  cout<<score<<" "<<searches<<" "<<out<<endl;
 }
}

#endif
