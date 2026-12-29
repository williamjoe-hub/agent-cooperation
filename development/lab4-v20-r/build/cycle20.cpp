// Realign two sequences of interactions, allowing different paths and faces.
// Input: public training grid, then (pose, list of target, resulting inventory).
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main oldmain
#include "search.cpp"
#undef main
#pragma GCC diagnostic pop
#include <unordered_map>
struct Goal {int obj,after,work;};
vector<Goal> goals5[2];
struct Status{
 State z; int at[2],orders,hist,acts,area;
 int priority;
};
struct Choice{int n=0,cmd[6];};
struct Tag{U key,extra;uint32_t epoch;int best;};
Tag stamps[1<<19];
uint32_t tick=0;
int precision=1;
int width5;
inline int desired(int i,int n){return goals5[i][n].obj;}
inline Choice opts(const Status&v,int i){
 auto &z=v.z;
 int s=z.s[i],f=mate[s],o=v.at[i];
 Choice out;
 if(o==goals5[i].size()){
   out.cmd[out.n++]=4;
   if(abs(s/4-z.s[1-i]/4)==1||abs(s/4-z.s[1-i]/4)==W)
      for(int a=0;a<4;++a)if(nxt[s][a]/4!=s/4)out.cmd[out.n++]=a;
   return out;
 }
 int target=desired(i,o);
 if(target==f)out.cmd[out.n++]=5;
 int d=reach[target][s];
 bool close=abs(s/4-z.s[1-i]/4)==1||abs(s/4-z.s[1-i]/4)==W;
 for(int a=0;a<4;++a){
    int t=nxt[s][a];if(t==s)continue;
    int q=reach[target][t];
    if(q<d||((precision||close)&&q==d&&t/4!=s/4)||
       (close&&q==d+1&&t/4!=s/4))out.cmd[out.n++]=a;
 }
 if(close||target==f||!out.n)out.cmd[out.n++]=4;
 return out;
}
inline bool interact5(Status&v,int i){
 auto&z=v.z;
 auto g=goals5[i][v.at[i]];
 int c=g.obj;
 if(board[c]!=2){
    v.orders+=interact(z,i);
 }else{
    int j=bit[c];
    int h=z.h[i],hold=(z.items/j)&3;
    if(h==1 && hold){
       z.h[i]=hold==1?3:hold==2?5:9;
       z.items&=~(3u*j);
    }else if(h!=1&&!hold){
       z.items+=j*(h==3?1:h==5?2:3);
       z.h[i]=1;
    }else return false;
 }
 if(z.h[i]!=g.after)return false;
 v.at[i]++;
 return true;
}
inline int remain5(const Status&v,int i){
 int n=v.at[i];
 if(n>=goals5[i].size())return 0;
 auto &g=goals5[i][n];
 int cost=reach[g.obj][v.z.s[i]];
 if(board[g.obj]==8&&g.after==9&&v.z.p[potAt(g.obj)]<=20)
   cost=max(cost,int(v.z.p[potAt(g.obj)])+1);
 return g.work+cost;
}
string solve5(Status start,int limit){
 vector<Status> beam={start},buf;
 vector<vector<Link>> trace;
 int best=-1;
 for(int t=0;t<limit;t++){
    ++tick;buf.clear();
    for(int k=0;k<int(beam.size());k++){
       auto&v=beam[k];
       Choice left=opts(v,0),right=opts(v,1);
       for(int x=0;x<left.n;++x)for(int y=0;y<right.n;++y){
           int a=left.cmd[x],b=right.cmd[y];
           Status u=v;State &z=u.z;
           int p=nxt[z.s[0]][a],q=nxt[z.s[1]][b];
           if(p/4==q/4||(p/4==z.s[1]/4&&q/4==z.s[0]/4))continue;
           if(a==5&&!interact5(u,0))continue;
           if(b==5&&!interact5(u,1))continue;
           z.s[0]=p;z.s[1]=q;
           int heat=0;
           for(int j=0;j<np;j++)if(z.p[j]<=20){
              if(z.p[j])z.p[j]--;
              heat+=21-z.p[j];
           }
           U key=pack(z),extra=u.at[0]*1024+u.at[1];
           Tag&tag=stamps[hash64(key^extra*0x9e3779b97f4a7c15ULL)&((1<<19)-1)];
           if(tag.epoch==tick&&tag.key==key&&tag.extra==extra)continue;
           tag={key,extra,tick,0};
           int l=remain5(u,0),r=remain5(u,1);
           int pp=-(l+r)*35-max(l,r)*25+heat*6+u.orders*6;
           u.priority=pp;u.hist=k;u.acts=a*6+b;
           buf.push_back(u);
           if(l+r==0){best=int(buf.size()-1);goto found;}
       }
    }
    if(buf.empty())break;
    if(buf.size()>width5){
       nth_element(buf.begin(),buf.begin()+width5,buf.end(),[](const auto&l,const auto&r){return l.priority>r.priority;});
       buf.resize(width5);
    }
    found:
    trace.emplace_back();
    for(const auto&u:buf)trace.back().push_back({u.hist,u.acts});
    if(best>=0)break;
    beam.swap(buf);
 }
 if(best<0)return "-";
 string s;
 for(int t=trace.size()-1;t>=0;--t){
    Link l=trace[t][best];
    s+=char('0'+l.acts%6);s+=char('0'+l.acts/6);
    best=l.from;
 }
 reverse(s.begin(),s.end());
 return s;
}
int main(){
 ios::sync_with_stdio(false);cin.tie(nullptr);setup();
 int n,limit,count;while (cin.good()){
 if(!(cin>>width5>>precision>>n))break;
 for(int line=0;line<n;line++){
   Status st{};st.z.h[0]=st.z.h[1]=1;st.z.p[0]=st.z.p[1]=23;
   memset(bit,0,sizeof bit);int bits=0;
   cin>>limit;
   for(int i=0;i<2;i++){
      cin>>st.z.s[i]>>count;auto&gs=goals5[i];gs.clear();
      for(int j=0;j<count;j++){
         int c,h;cin>>c>>h;gs.push_back({c,h,0});
         if(board[c]==2&&!bit[c])bit[c]=1<<(2*bits++);
      }
      for(int j=count-2;j>=0;j--)gs[j].work=gs[j+1].work+cost[gs[j].obj][gs[j+1].obj];
   }
   if(bits>15) return 2;
   cout<<solve5(st,limit)<<endl;
 }
}
}
