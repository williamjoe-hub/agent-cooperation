// Primitive-action Pareto BFS. All mechanics and carts from search.cpp except
// counter exchange order, canonical orientations and reward-ordered visited bits.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main oldmain
#include "search.cpp"
#undef main
#pragma GCC diagnostic pop

struct Choice{int a,x;};
int eq[MAXS],id[MAXS];int N=0;
int lim=400,goal=16,idx=6,dir=0;
void config(){
 ctrs.clear();memset(bit,0,sizeof bit);
 for(int c=0;c<W*H;c++) if(board[c]==2){
  if((idx==4 && c>=18&&c<=21)||(idx==2&&c%5==2&&c>=7&&c<=17)||(idx==6&&c==30&&dir>0)||(idx==3&&c==15)||(idx==1&&c==12)){
    bit[c]=1<<(ctrs.size()*2);ctrs.push_back(c);
  }
 }
 for(int p:floor_){
   int generic=-1;
   for(int i=0;i<4;i++){
     int s=p*4+i,c=mate[s];
     if(board[c]<=2&&!bit[c]){
       if(generic<0)generic=s;
       eq[s]=generic;
     }else eq[s]=s;
     if(eq[s]==s)id[s]=N++;else id[s]=id[generic];
   }
 }
}
inline int idxHand(int h){return h==9?3:h>>1;}
inline int key(const State& z){
 int a=id[z.s[0]]*4+idxHand(z.h[0]),b=id[z.s[1]]*4+idxHand(z.h[1]);
 int pairid=idx==6&&!dir?max(a,b)*(max(a,b)+1)/2+min(a,b):a*N*4+b;
 int t=idx==4?__builtin_ia32_pext_si(z.items,0x55):z.items;
 return ((t*16*N*N+pairid)*24+z.p[0])*24+z.p[1];
}
struct Hist{int from;unsigned char acts;};
struct Live{State z;int history,r;};
inline int moves(State& z,int i,Choice* cs){
 int s=z.s[i],c=mate[s],h=z.h[i],n=0;
 if((h==3&&board[c]==8&&i==1)||(h==1&&bit[c]&&(!relay||!feeder[s]))||valid(z,i,c))cs[n++]={5,s};
 for(int a=0;a<4;a++){
   int x=nxt[s][a];
   if(x/4!=s/4||(s!=x&&(valid(z,i,mate[x],true)||bit[mate[x]]||(h==3&&board[mate[x]]==8))))cs[n++]={a,eq[x]};
 }
 cs[n++]={4,s};return n;
}
int main(){
 setup();cin>>idx>>goal>>lim>>dir;
 config();
 int stock=idx==2?64:idx==4?16:dir?4:1;
 vector<int8_t> seen(16*N*N*24*24*stock,-1);cerr<<"N="<<N<<" size="<<seen.size()<<endl;
 vector<Live> cur,nxts;
 deque<uint64_t> hist(1);
 vector<int> early;
 vector<int> found(goal+1);
 auto add=[&](int s,int t){
   if(eq[s]!=s||eq[t]!=t||s/4==t/4)return;
   State z{0,{(uint16_t)s,(uint16_t)t},{1,1},{23,23}};
   if(seen[key(z)]!=-1)return;seen[key(z)]=0;
   hist.push_back((s<<12)|t);
   cur.push_back({z,int(hist.size()-1),0});
 };
 if(idx==2){
  for(int t:floor_)for(int s:floor_)if((s%5==1) != (t%5==1)&&((s%5==1)==(dir==0)))
    for(int i=0;i<16;i++)add(s*4+i%4,t*4+i/4);
 }else if(idx==3){for(int s:floor_)for(int t:floor_)if((s%9<4)!=(t%9<4))for(int i=0;i<16;i++)add(4*s+i/4,4*t+i%4);
 }else if(idx==4&&dir>0){
    for(int a=0;a<4;a++)for(int b=0;b<4;b++){add(4*27+1,4*12+b);add(4*28+1,4*11+b);}
 }else{
  for(int t:floor_)for(int s:floor_)for(int i=0;i<16;i++)add(s*4+i%4,t*4+i/4);
 }
 int base=hist.size();int best=0;
 for(int t=1;t<=lim;t++){
   nxts.clear();
   for(auto it : cur){
     State z=it.z;
     Choice A[6],B[6];int n=moves(z,0,A),m=moves(z,1,B);
     for(int i=0;i<n;i++){
       State ya=z;int served=it.r;
       if(A[i].a==5){int h=ya.h[0];served+=interact(ya,0);if(h==ya.h[0])continue;}
       ya.s[0]=A[i].x;
       for(int j=0;j<m;j++){
         int x=A[i].x/4,y=B[j].x/4;
         if(x==y|| (x==z.s[1]/4&&y==z.s[0]/4))continue;
         State v=ya;
         int count=served;
         if(B[j].a==5){int h=v.h[1];count+=interact(v,1);if(h==v.h[1])continue;}
         v.s[1]=B[j].x;
         for(auto& u:v.p)if(u<=20&&u)--u;
         if(count<best-2)continue;
         int k=key(v);
         if(seen[k]>=count)continue;
         seen[k]=count;
         int loc=hist.size();
         if(loc>=146000000){cerr<<"aborted "<<loc<<endl;return 1;}
         hist.push_back((uint64_t(it.history)<<6)|(6*A[i].a+B[j].a));
         nxts.push_back({v,loc,count});
         if(count>best){
            best=count;cerr<<"order "<<best<<" @"<<t<<" visited "<<loc<<endl;
            int p=loc;string path;
            while(p>=base){uint64_t e=hist[p];int a=e%64;p=e>>6;path+=char('0'+a%6);path+=char('0'+a/6);}
            reverse(path.begin(),path.end());
            cout<<best<<" "<<t<<" "<<(hist[p]>>12)<<" "<<(hist[p]&4095)<<" "<<path<<endl;
            if(best>=goal)return 0;
         }
       }
     }
   }
   cur.swap(nxts);
 }
}



