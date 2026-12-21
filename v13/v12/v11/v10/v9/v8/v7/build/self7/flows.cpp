// Offline joint beam search. Use simultaneous plans to specific interaction faces.
#define main legacy
#include "search.cpp"
#undef main
int index7,quota,diversity;
int ds[MAXS][MAXS],choices[MAXS][MAXS][5];
vector<int> ps[10],on,bl,lr,rl;
struct Arch{
 State z;int g[2],val,ar,prev,act;
 float score;
};
struct Opt{int g,a;};
void init(){
 memset(bit,0,sizeof bit);ctrs.clear();
 vector<pair<int,int>> rev[MAXS];
 for(int c:floor_)for(int i=0;i<4;i++)for(int a=0;a<4;a++)rev[nxt[c*4+i][a]].push_back({c*4+i,a});
 for(int c=0;c<W*H;c++)for(int s:faces[c]){
    int b=board[c];
    if(b==2){
     if(faces[c].size()<2)continue;
     bool allow=(index7==7&&(c==31||c==40||c==49))||(index7==9&&(c%W==3||c%W==5))||index7==4||index7==8||index7==1||index7==2;
     if(!allow)continue;
     if(!bit[c]){bit[c]=1<<(2*ctrs.size());ctrs.push_back(c);}
    }
    ps[b].push_back(s);
    fill(ds[s],ds[s]+MAXS,INF);queue<int>Q;Q.push(s);ds[s][s]=1;
    while(!Q.empty()){
     auto u=Q.front();Q.pop();
     for(auto [v,m]:rev[u])if(ds[s][v]==INF){ds[s][v]=ds[s][u]+1;Q.push(v);}
    }
    for(int t:floor_)for(int r=4*t;r<4*t+4;r++){
     int n=0;
     for(int i=0;i<4;i++)if(ds[s][nxt[r][i]]<ds[s][r])choices[s][r][++n]=i;
     choices[s][r][0]=n;
    }
 }
 for(int s:ps[2]){
    int c=mate[s];
    bool left= index7==4?(s%4==0):s%4==2;
    if(left){
      if(index7!=7||c!=49)on.push_back(s);
      if(index7!=9&&index7!=4)bl.push_back(s);
    } else {
      if(index7!=9||s%4==3)rl.push_back(s);
    }
 }
}
bool apply(State&z,int i){
 int c=mate[z.s[i]];
 if(board[c]!=2){int h=z.h[i];interact(z,i);return z.h[i]!=h;}
 int b=bit[c],u=itemAt(z,c);if(!b)return false;
 if(z.h[i]==1&&u){z.h[i]=u==1?3:5;z.items-=b*u;return true;}
 if(!u&&(z.h[i]==3||z.h[i]==5)){z.items+=b*(z.h[i]==3?1:2);z.h[i]=1;return true;}
 return false;
}
int options(const Arch&m,int i,Opt*x){
 auto& z=m.z;int s=z.s[i],h=z.h[i],g=m.g[i],k=0;
 int s2=z.s[1-i],g2=m.g[1-i],h2=z.h[1-i];
 auto add=[&](int u){
  if(ds[u][s]>=INF)return;
  if(u==s){
    if(board[mate[u]]==2){
     if(h==1&&!itemAt(z,mate[s])){
       if(g2&&mate[g2]==mate[s]&&h2!=1) x[k++]={s,4};
       if(i==0)return;
     }
    }else if(board[mate[u]]==8&&((h==3&&z.p[potAt(mate[u])]<=20)||(h==5&&z.p[potAt(mate[u])]!=0))){
      if(h==5&&z.p[potAt(mate[u])]<=20)x[k++]={s,4};
      return;
    }
    x[k++]={s,5};return;
  }
  auto*p=choices[u][s];int n=p[0];if(n==0)return;
  int r=(s^u^(diversity>>2))%n;
  x[k++]={u,p[r+1]};
  if(n>1&&(abs(s/4-s2/4)<=2*W+1||diversity%2))
   for(int j=0;j<n;j++)if(j!=r)x[k++]={u,p[j+1]};
 };
 if(g)add(g);
 else if(h==1){
  if(m.val<quota)for(int t:ps[4])add(t);
  if(min(z.p[0],z.p[1])<=21||index7==8||index7==2)for(int t:ps[6])add(t);
  for(int t:rl)if(itemAt(z,mate[t])||mate[g2]==mate[t]||(h2==3||h2==5)&&!g2)add(t);
 }else if(h==3){
  for(int t:ps[8])if(z.p[potAt(mate[t])]>20)add(t);
  for(int t:on)if(!itemAt(z,mate[t]))add(t);
 }else if(h==5){
  for(int t:ps[8])if(z.p[potAt(mate[t])]<=21)add(t);
  for(int t:bl)if(!itemAt(z,mate[t]))add(t);
 }else for(int t:ps[7])add(t);
 if((!g&&m.val+2>=quota)||!k)x[k++]={0,4};else if(abs(s/4-s2/4)==1||abs(s/4-s2/4)==W)x[k++]={g,4};
 return k;
}
float stage[2],oven,seedO,stockO,stockB,holdB,pen,linker,closeweight,loss;
float score(Arch&m,int time){
 auto& z=m.z;
 float ret=64*m.val+q.area*m.ar;
 int loaded=0,dish=0,soups=0;
 for(int j=0;j<2;j++){
  int p=z.p[j],cnt=min(3,23-p);loaded+=cnt;
  ret+=stage[j]*cnt+max(0,20-p)*oven;
  if(time>360&&p>20)ret-=cnt*loss*(time-360)/40;
 }
 uint32_t v=z.items;
 while(v){
  int j=__builtin_ctz(v)>>1,c=ctrs[j],val=(v>>(2*j))&3;v&=v-1;
  if(val==1){
    ret+=stockO;loaded++;
    if(index7==9)ret+=(c%W>W/2?linker:0)-.5f*(c/W-1);
    if(index7==7)ret-=(c/W-3)*1.5f;
  }else{ret+=stockB;dish++;}
 }
 for(int i=0;i<2;i++){
   int s=z.s[i],h=z.h[i],g=m.g[i],d=g?ds[g][s]:0,c=mate[g],type=board[c];
   float now=0;
   if(h==3){now=seedO+min(10,nearO[s])*.6f;loaded++;}
   if(h==5){now=holdB;dish++;}
   if(h==9){now=63-nearX[s]*.9f;loaded+=3;soups++;}
   if(g&&h!=9){
     float next=0;
     if(type==4)next=seedO;
     if(type==6)next=holdB;
     if(type==7)next=5;
     if(type==8)next=(h==3?stage[potAt(c)]:64-3*stage[potAt(c)]-20*oven-5);
     if(type==2)next=h==1?5:h==3?stockO:stockB;
     now+=closeweight*(next-now-d*.9f);
   }
   ret+=now;
 }
 ret-=pen*max(0,loaded+3*(m.val-quota));
 ret-=pen*max(0,dish+m.val+soups-quota);
 ret-=max(0,dish-1)*2.f;
 return ret;
}
struct Seen {U key;uint32_t d;int v;};
static Seen memo[1<<21];
int main(){
 setup();int width,horizon,seed,s0,s1;
 cin>>width>>horizon>>seed>>s0>>s1>>index7>>quota>>diversity;
 cin>>stage[0]>>stage[1]>>oven>>seedO>>stockO>>stockB>>holdB>>pen>>linker>>closeweight>>loss>>q.noise>>q.area;
 noise=seed+123;init();
 vector<Arch>B(1),V;vector<vector<Link>> history;
 B[0].z=State{0,{(uint16_t)s0,(uint16_t)s1},{1,1},{23,23}};
 int best=0,who=0,finish=0;
 for(int t=0;t<horizon;t++){
   V.clear();
   for(int n=0;n<B.size();n++){
    auto&m=B[n];Opt left[80],right[80];int nl=options(m,0,left),nr=options(m,1,right);
    for(int l=0;l<nl;l++)for(int r=0;r<nr;r++){
      int a=left[l].a,b=right[r].a;
      Arch c=m;auto &z=c.z;
      int x=nxt[z.s[0]][a],y=nxt[z.s[1]][b];
      if(x/4==y/4||(x/4==z.s[1]/4&&y/4==z.s[0]/4))continue;
      if(a==5){c.val+=(z.h[0]==9);if(!apply(z,0))continue;}
      if(b==5){c.val+=(z.h[1]==9);if(!apply(z,1))continue;}
      z.s[0]=x;z.s[1]=y;
      for(auto&p:z.p)if(p<=20&&p)p--;
      c.g[0]=a==5?0:left[l].g;c.g[1]=b==5?0:right[r].g;
      U key=pack(z);uint32_t d=c.g[0]*512+c.g[1];
      auto& slot=memo[hash64(key^(d*0x9e3779b97f4a7c15ULL))&((1<<21)-1)];
      if(slot.key==key&&slot.d==d&&slot.v>=c.val)continue;
      slot={key,d,c.val};c.ar+=c.val;c.prev=n;c.act=6*a+b;
      if(c.val>best){best=c.val;finish=t+1;who=V.size();}
      c.score=score(c,t)+q.noise*rnd();V.push_back(c);
    }
   }
   if(V.empty())break;
   if(best<quota&&V.size()>width){
     nth_element(V.begin(),V.begin()+width,V.end(),[](auto&a,auto&b){return a.score>b.score;});
     V.resize(width);
   }
   history.emplace_back();
   for(int j=0;j<V.size();j++){
    auto&m=V[j];history.back().push_back({m.prev,m.act});
    if(finish==t+1&&m.val==best)who=j;
   }
   if(best>=quota)break;
   B.swap(V);
 }
 if(finish&&who>=history[finish-1].size()){cout<<0<<" -"<<endl;return 0;}
 string path;
 for(int t=finish-1;t>=0;t--){auto a=history[t][who];who=a.from;path+=char('0'+a.acts%6);path+=char('0'+a.acts/6);}
 reverse(path.begin(),path.end());
 cout<<best<<" "<<path<<endl;
}

