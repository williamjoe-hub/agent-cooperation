// Joint beam search over workstation interactions in multiroom training maps.
// Share the motion rules and state encoding with the primitive-action search.
#include <cstdlib>
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main original_main
#include "search.cpp"
#undef main
#pragma GCC diagnostic pop
// Every legal workstation face has a reverse BFS route.
int dis[MAXS][MAXS],go[MAXS][MAXS];
vector<int> opp[10];
void goals_setup(){
 vector<pair<int,int>> rev[MAXS];
 for(int c:floor_)for(int d=0;d<4;d++)for(int a=0;a<4;a++)
   rev[nxt[c*4+d][a]].push_back({c*4+d,a});
 ctrs.clear();memset(bit,0,sizeof bit);
 for(int c=0;c<W*H;c++){
   if(board[c]==2){
     if(faces[c].size()<2 || board[c-1]!=1|| board[c+1]!=1) continue;
     bit[c]=1<<(ctrs.size()*2);ctrs.push_back(c);
   }
   for(int s:faces[c]){
     if(board[c]==2 && s%4!=2 && s%4!=3)continue;
     opp[board[c]].push_back(s);
     fill(dis[s],dis[s]+MAXS,INF);dis[s][s]=1;go[s][s]=5;
     queue<int> Q;Q.push(s);
     while(!Q.empty()){
       int a=Q.front();Q.pop();
       for(auto [v,m]:rev[a])if(dis[s][v]==INF){
         dis[s][v]=dis[s][a]+1; go[s][v]=m;Q.push(v);
       }
     }
   }
 }
}
struct Act{int goal,a;};
struct M{State z; int dest[2],reward,area,from,acts;float rank;};
// Use a final ingredient budget when close to the 13-order target.
// Training modes: baseline (0), final budget (1), simultaneous relays (2).
int quota=13,mode=1;
// A cook commits to a route until an interaction. The ingredient flow runs
// from the source side to the delivery side through shared counters.
int options(const M& m,int i,Act*res){
 int s=m.z.s[i], h=m.z.h[i],k=0,g=m.dest[i];
 auto add=[&](int target){res[k++]={target,go[target][s]};};
 if(g)add(g);
 else if(h==1){
   for(int t:opp[4])add(t);
   if(min(m.z.p[0],m.z.p[1])<=20)for(int t:opp[6])add(t);
   for(int t:opp[2])if(t%4==3){
     int c=mate[t];
     if(itemAt(m.z,c)||mate[m.dest[1-i]]==c||((m.z.h[1-i]==3||c%W<W/2) && (m.z.s[1-i]/4%W<c%W||c%W<W/2)))add(t);
   }
 }else if(h==3){
   for(int t:opp[8])if(m.z.p[potAt(mate[t])]>20)add(t);
   for(int t:opp[2])if(t%4==2 && t/4%W>=s/4%W && !itemAt(m.z,mate[t]))add(t);
 }else if(h==5){
   for(int t:opp[8])if(m.z.p[potAt(mate[t])]<=20 && t%4!=2)add(t);
 }else if(h==9)for(int t:opp[7])add(t);
 for(int j=0;j<k;j++)if(res[j].a==5&&!valid(m.z,i,mate[s])){
   if(h==5 || (h==1&&mate[s]%W<W/2)|| (h==1&&m.z.h[1-i]==3 && mate[m.dest[1-i]]==mate[s]))res[j].a=4;
   else res[j--]=res[--k];
 }
 if(mode && !g && m.reward>=quota-2)res[k++]={0,4};
 return k;
}
// Progress credits loaded ingredients, cooking, stocked counters and plates.
// Longer assigned routes cost more and surplus ingredients lose their value.
float evaluate(const M& m){
 auto& z=m.z;
 float v= m.reward*64.0f + m.area*q.area;

 for(int j=0;j<np;j++){
   int t=z.p[j];
   v+=min(3,23-t)*(j? q.fill:q.cook)+max(0,20-t)*q.dist;
 }
 uint32_t b=z.items;
 while(b){
   int j=__builtin_ctz(b)/2,c=ctrs[j];b&=b-1;
   v+=q.stock+(c%W>W/2?q.extra:0);
   if(mode==2)v-=.43f*(c/W-1);
 }
 for(int i=0;i<2;i++){
   int h=z.h[i],s=z.s[i],g=m.dest[i];
   if(h==3)v+=q.carry+min(11,nearO[s])*.59f;
   if(h==5)v+=7.5f;
   if(h==9)v+=59.f-nearX[s]*.7f;
   if(g){
     int d=dis[g][s];
     float tar=0;
     int type=board[mate[g]];
     if(type==4)tar=q.carry;
     if(type==6)tar=7.5f;
     if(type==8)tar=(h==3?(potAt(mate[g])?q.fill:q.cook):14.5f);
     if(type==7)tar=5;
     if(type==2)tar=(h==1?5:q.stock)+(mate[g]%W>W/2?4:0);
     if(h==3)tar-=q.carry+min(11,nearO[s])*.59f;
     v+=.55f*(tar-d*.9f);
   }
 }
 int ingredients=__builtin_popcount(z.items);
 for(int i=0;i<2;i++)ingredients+=(z.h[i]==3)+3*(z.h[i]==9)+min(3,23-z.p[i]);
 if(mode)v-=max(0,ingredients+3*(m.reward-quota))*12;
 return v;
}
int main(){
 setup();goals_setup();int width,horizon,seed,s0,s1;
 cin>>width>>horizon>>seed>>s0>>s1;
 cin>>q.fill>>q.cook>>q.carry>>q.stock>>q.dist>>q.noise>>q.area>>q.extra;noise=seed+123;
  if(const char* setting=getenv("LAB4_RELAY_MODE"))mode=atoi(setting);

 vector<M> beam(1),buf;vector<vector<Link>> history;
 beam[0].z=State{0,{(uint16_t)s0,(uint16_t)s1},{1,1},{23,23}};
 buf.reserve(width*10);
 int best=0,area=0,tbest=0,who=0,total=0;
 for(int t=0;t<horizon;t++){
   buf.clear();
   for(int j=0;j<(int)beam.size();j++){
     auto &m=beam[j];auto&z=m.z;
     Act l[40],r[40];int n=options(m,0,l),k=options(m,1,r);
     for(int i=0;i<n;i++)for(int b=0;b<k;b++){
       int a0=l[i].a,a1=r[b].a;
       // Cook 0 interacts first. Cook 1 may take the onion in that same tick.
       if(mode==2 && a0==5 && a1==4 && z.h[1]==1 && z.h[0]==3 && mate[z.s[0]]==mate[z.s[1]] && board[mate[z.s[1]]]==2) a1=5;
       int u=nxt[z.s[0]][a0]/4,w=nxt[z.s[1]][a1]/4;
       if(u==w || (u==z.s[1]/4 && w==z.s[0]/4))continue;
       M x=m;
       x.reward+=advance(x.z,a0,a1);
       x.dest[0]=a0==5?0:l[i].goal;x.dest[1]=a1==5?0:r[b].goal;
       x.from=j;x.acts=6*a0+a1;x.area+=x.reward;
       U key=pack(x.z)^((U)x.dest[0]<<56)^((U)x.dest[1]<<48);
       // The baseline used a coarser hash. Later trials separate both targets.
       if(mode==0)key=pack(x.z)^((U)x.dest[0]<<50)^((U)x.dest[1]<<41);
       auto& slot=tab[hash64(key)&(NH-1)];
       if(slot.id==key&&slot.value>=x.reward)continue;
       slot={key,x.reward};
       x.rank=evaluate(x)+q.noise*rnd();
       buf.push_back(x);
     }
   }
   total+=buf.size();if(buf.empty())break;
   if(buf.size()>(size_t)width){
     nth_element(buf.begin(),buf.begin()+width,buf.end(),[](const M&a,const M&b){return a.rank>b.rank;});
     buf.resize(width);
   }
   history.emplace_back();auto&links=history.back();links.reserve(buf.size());
   for(auto&m:buf){
     if(m.reward>best){best=m.reward;tbest=t+1;who=links.size();area=m.area+(horizon-tbest)*best;}
     links.push_back({m.from,m.acts});
   }
   beam.swap(buf);
 }
 string path;
 for(int t=tbest-1;t>=0;t--){auto a=history[t][who];who=a.from;path+=char('0'+a.acts%6);path+=char('0'+a.acts/6);}
 reverse(path.begin(),path.end());path.resize(horizon*2,'4');
 cout<<best<<" "<<area<<" "<<total<<" "<<path<<endl;
}
