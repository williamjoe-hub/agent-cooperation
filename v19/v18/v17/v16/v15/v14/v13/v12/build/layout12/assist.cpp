// Primitive-action Pareto BFS. All mechanics and carts from search.cpp except
// counter exchange order, canonical orientations and reward-ordered visited bits.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main oldmain
// Offline cooperative trajectory search. Only visible rules of the kitchen are modeled.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include <string>
#include <queue>
#include <random>
using namespace std;
using U=uint64_t;
constexpr int MAXS=512,MAXC=128,INF=50;
int W,H,D[4],board[MAXC],mate[MAXS],nxt[MAXS][6],reach[MAXC][MAXS],cost[MAXC][MAXC];
vector<int> floor_,onions,plates,pots,goals,ctrs,faces[MAXC];
int bit[MAXC],nearO[MAXS],nearB[MAXS],nearX[MAXS],nearP[MAXS],nearR[MAXS],gap[MAXC];
bool feeder[MAXS],relay;
int cap[4],np;
struct State {
  uint32_t items;
  uint16_t s[2];
  uint8_t h[2],p[2];
};
struct Node {
  State z;
  int reward,area,from,acts;
  float rank;
};
struct Link {int from,acts;};
int distanceTo(int s,const vector<int>&v){
  int a=INF; for(int x:v)a=min(a,reach[x][s]);return a;
}
void setup(){
    cin>>W>>H; D[0]=-W;D[1]=W;D[2]=1;D[3]=-1;
    for(int c=0;c<W*H;c++){
        char a;cin>>a;int obj=string("_.WqObBXP").find(a);board[c]=obj;
        if(obj==1)floor_.push_back(c);
        if(obj==4)onions.push_back(c);
        if(obj==6)plates.push_back(c);
        if(obj==7)goals.push_back(c);
        if(obj==8)pots.push_back(c);
    }
    vector<int> rev[MAXS];
    for(int c:floor_)for(int i=0;i<4;i++){
        int s=c*4+i;mate[s]=c+D[i];
        if(board[mate[s]]!=1)faces[mate[s]].push_back(s);
        for(int a=0;a<4;a++){
            int b=c+D[a];
            int t=(board[b]==1?b:c)*4+a;
            nxt[s][a]=t;
            rev[t].push_back(s);
        }
        nxt[s][4]=nxt[s][5]=s;
    }
    for(int c=0;c<W*H;c++){
        fill(reach[c],reach[c]+MAXS,INF);queue<int>q;
        for(int s:faces[c]){reach[c][s]=1;q.push(s);}
        while(!q.empty()){
            int s=q.front();q.pop();
            for(int t:rev[s]) if(reach[c][t]==INF){reach[c][t]=reach[c][s]+1;q.push(t);}
        }
    }
    for(int c=0;c<W*H;c++)for(int j=0;j<W*H;j++){
        int x=INF;for(int s:faces[c]) x=min(x,reach[j][s]);cost[c][j]=x;
    }
    for(int c:floor_)for(int i=0;i<4;i++){
        int s=c*4+i;nearO[s]=distanceTo(s,onions);nearB[s]=distanceTo(s,plates);
        nearX[s]=distanceTo(s,goals);nearP[s]=distanceTo(s,pots);
        feeder[s]=nearP[s]==INF;relay|=feeder[s];
    }
    np=pots.size();
    for(int c=0;c<W*H;c++)if(board[c]==2 && !faces[c].empty()){
        bool feed=false,cook=false;
        int best=INF,whole=INF;
        for(int s:faces[c]){
            feed|=feeder[s]; cook|=!feeder[s];
            best=min(best,nearP[s]);
            whole=min(whole,nearO[s]);
        }
        gap[c]=best;
        bool shortcut=false;
        for(int s:faces[c])for(int t:faces[c]){
            if(nearO[s]+nearP[t]+1<nearP[s]+nearO[s])shortcut=true;
        }
        if((relay && feed && cook) || (!relay && ((shortcut && whole+best<=14) || (np==1 && best<=4)))){
            if(ctrs.size()<15){bit[c]=1<<(ctrs.size()*2);ctrs.push_back(c);}
        }
    }
    for(int c:floor_)for(int i=0;i<4;i++)nearR[4*c+i]=distanceTo(4*c+i,ctrs);
}
inline U hash64(U x) {
    x ^= x>>30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x>>27; x *= 0x94d049bb133111ebULL;
    return x^(x>>31);
}
inline U pack(const State&z){
    return ((U)z.items<<34) | ((U)z.s[0]<<25) | ((U)z.s[1]<<16)
        | ((U)(z.h[0]>>1)<<13) | ((U)(z.h[1]>>1)<<10) | ((U)z.p[0]<<5) | z.p[1];
}
inline int potAt(int c){return c==pots[0]?0:1;}
inline int itemAt(const State&z,int c){return bit[c]?(z.items/bit[c])&3:0;}
int mode12=0;
inline bool valid(const State&z,int i,int c,bool turning=false){
    int h=z.h[i];
    switch(board[c]){
    case 4: case 6:return h==1;
    case 7:return h==9;
    case 8:return (h==3&&z.p[potAt(c)]>20)||(h==5&&z.p[potAt(c)]<=(turning?5:0));
    case 2:
        if(!bit[c]) return false;
        if(h==1)return itemAt(z,c);
        if(itemAt(z,c))return false;
        if(feeder[z.s[i]])return true;
        return !relay && (h==3 || (h==5&&c==18&&mode12==1) ||(h==9&&c==21&&mode12==2));
    }
    return false;
}
inline int interact(State&z,int i){
    int c=mate[z.s[i]]; auto &h=z.h[i];
    if(!valid(z,i,c))return 0;
    switch(board[c]){
    case 4: h=3;break;
    case 6: h=5;break;
    case 7: h=1;return 1;
    case 8: if(h==3){z.p[potAt(c)]--;h=1;}else{z.p[potAt(c)]=23;h=9;}break;
    case 2:
        if(h!=1){z.items+=bit[c]*(h==3?1:h==5?2:3);h=1;}
        else{h=itemAt(z,c)==1?3:itemAt(z,c)==2?5:9;z.items&=~(bit[c]*3u);}
    }
    return 0;
}
inline int advance(State&z,int a,int b){
    int r=0;if(a==5)r+=interact(z,0);if(b==5)r+=interact(z,1);
    z.s[0]=nxt[z.s[0]][a];z.s[1]=nxt[z.s[1]][b];
    for(auto&v:z.p)if(v<=20&&v)v--;
    return r;
}
struct Params{float fill,cook,carry,stock,dist,noise,area,extra;};
Params q;
float potval[24];
float progress(const State&z){
    float v=potval[z.p[0]]+(np==2?potval[z.p[1]]:0);
    int need=0,busy=0,eta=40;
    for(int j=0;j<np;j++){
        int t=z.p[j];
        if(t>20)need+=t-20;
        else{busy++;eta=min(eta,t);}
    }
    int nOnion=0,nPlate=0;
    int onionDist[2]={nearO[z.s[0]],nearO[z.s[1]]};
    int plateDist[2]={nearB[z.s[0]],nearB[z.s[1]]};
    if(z.items){
        uint32_t b=z.items;
        while(b){
            int j=__builtin_ctz(b)/2;
            int c=ctrs[j],h=(b>>(2*j))&3; b &= ~(3u<<(j*2));
            if(h==1){
                ++nOnion;
                v+=q.stock-.003f*min(12,gap[c]);
            }else{
                nPlate++;v+=q.stock*.79f;
            }
            for(int i=0;i<2;i++)if(!feeder[z.s[i]]){
                int &d=h==1?onionDist[i]:plateDist[i];
                d=min(d,reach[c][z.s[i]]);
            }
        }
    }
    int heldP=(z.h[0]==5)+(z.h[1]==5);
    for(int i=0;i<2;i++){
        int s=z.s[i],h=z.h[i];
        int op=30,bp=30;
        for(int j=0;j<np;j++){
            int d=reach[pots[j]][s];
            if(z.p[j]>20)op=min(op,d+z.p[j]-21);
            else bp=min(bp,max(d,int(z.p[j])+1));
        }
        if(h==9)v+=.988f-q.dist*nearX[s];
        else if(h==3){
            nOnion++;
            if(feeder[s])v+=q.stock*.86f-q.dist*.55f*nearR[s];
            else v+=q.fill-.008f-q.dist*min(13,op>=30?nearP[s]+3:op);
        } else if(h==5){
            nPlate++;
            if(feeder[s])v+=q.stock*.7f-q.dist*.5f*nearR[s];
            else v+=q.carry-q.dist*(.63f*min(bp,18)+.32f*min(nearP[s],10));
        }else{
            int d=onionDist[i];
            if(busy>heldP)d=min(d,plateDist[i]+eta/6);
            if(!need)d=min(d,plateDist[i]);
            if(d>=30)d=nearR[s]+3;
            v-=q.dist*.88f*min(d,15);
        }
    }
    v-=q.extra*max(0,nOnion-max(need,1));
    v-=q.extra*1.5f*max(0,nPlate-busy);
    v-=.043f*max(0,nPlate-1);
    return v;
}
inline int actions(const State&z,int i,int*as){
    int s=z.s[i],k=0;
    for(int a=0;a<4;a++){
        int t=nxt[s][a];
        if(t/4!=s/4 || (s!=t && valid(z,i,mate[t],true)))as[k++]=a;
    }
    if(valid(z,i,mate[s]))as[k++]=5;
    as[k++]=4;return k;
}
struct Record{U id;int value;};
const int NH=1<<21;
vector<Record> tab(NH);
uint64_t noise;
inline float rnd(){
    noise^=noise<<13;noise^=noise>>7;noise^=noise<<17;return (noise&65535)*.000015259f;
}
void solve(int width,int horizon,int seed){
    int s0,s1;cin>>s0>>s1;
    cin>>q.fill>>q.cook>>q.carry>>q.stock>>q.dist>>q.noise>>q.area>>q.extra;
    for(int v=0;v<=23;v++)potval[v]=v>20?(23-v)*q.fill:3*q.fill+q.cook*(20-v)/20;
    noise=seed+123;
    vector<Node> beam(1),buf;
    vector<vector<Link>> history;
    beam[0].z=State{0,{(uint16_t)s0,(uint16_t)s1},{1,1},{23,23}};
    buf.reserve(width*25);
    int total=0;
    for(int time=0;time<horizon;time++){
        buf.clear();
        for(int j=0;j<(int)beam.size();j++){
            const auto &par=beam[j];auto &z=par.z;
            int l[6],r[6],n=actions(z,0,l),m=actions(z,1,r);
            for(int i=0;i<n;i++)for(int b=0;b<m;b++){
                int a0=l[i],a1=r[b];
                int u=nxt[z.s[0]][a0]/4,w=nxt[z.s[1]][a1]/4;
                if(u==w || (u==z.s[1]/4 && w==z.s[0]/4))continue;
                Node child=par;
                child.reward+=advance(child.z,a0,a1);
                auto key=pack(child.z);
                auto &slot=tab[hash64(key)&(NH-1)];
                // Dominance at an identical physical state. A higher delivery
                // count always dominates an earlier low-return visit here.
                if(slot.id==key && slot.value>=child.reward)continue;
                slot={key,child.reward};
                child.from=j; child.acts=6*a0+a1;child.area+=child.reward;
                float h=progress(child.z);
                if(time>=horizon-22){
                    int soup=(child.z.h[0]==9)+(child.z.h[1]==9);
                    h=.55f*h+.26f*soup;
                }
                child.rank=child.reward+h+q.noise*rnd()+q.area*child.area;
                buf.push_back(child);
            }
        }
        total+=buf.size();
        if(buf.empty())break;
        if(buf.size()>(size_t)width){
            nth_element(buf.begin(),buf.begin()+width,buf.end(),[](const Node&a,const Node&b){return a.rank>b.rank;});
            buf.resize(width);
        }
        history.emplace_back();
        auto&links=history.back();links.reserve(buf.size());
        for(auto&n:buf)links.push_back({n.from,n.acts});
        beam.swap(buf);
    }
    int i=max_element(beam.begin(),beam.end(),[](const Node&a,const Node&b){
        return a.reward!=b.reward?a.reward<b.reward:a.area<b.area;})-beam.begin();
    cout<<beam[i].reward<<" "<<beam[i].area<<" "<<total<<" ";
    string path;
    for(int t=history.size()-1;t>=0;t--){
        auto a=history[t][i];i=a.from;
        path+=char('0'+a.acts%6);path+=char('0'+a.acts/6);
    }
    reverse(path.begin(),path.end());
    cout<<path<<endl;
}
int main(){
    setup();int width,horizon,seed;
    cin>>width>>horizon>>seed;solve(width,horizon,seed);
}


#undef main
#pragma GCC diagnostic pop

struct Choice{int a,x;};
int eq[MAXS],id[MAXS];int N=0;
int lim=400,goal=16,idx=6,dir=0;
void config(){
 ctrs.clear();memset(bit,0,sizeof bit);
 for(int c=0;c<W*H;c++) if(board[c]==2){
  if((idx==4 && c>=18&&c<=21)||(idx==2&&c%5==2&&c>=7&&c<=17)||(idx==6&&c==30&&dir>0)){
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
 int t=idx==4?(__builtin_ia32_pext_si(z.items,0x55) + 16*((z.items&(mode12==1?2:128))!=0)):z.items;
 return ((t*16*N*N+pairid)*24+z.p[0])*24+z.p[1];
}
struct Hist{int from;unsigned char acts;};
struct Live{State z;int history,r;};
inline int moves(State& z,int i,Choice* cs){
 int s=z.s[i],c=mate[s],h=z.h[i],n=0;
 if(h==1&&bit[c]&&(!relay||!feeder[s])||valid(z,i,c))cs[n++]={5,s};
 for(int a=0;a<4;a++){
   int x=nxt[s][a];
   if(x/4!=s/4||(s!=x&&(valid(z,i,mate[x],true)||bit[mate[x]])))cs[n++]={a,eq[x]};
 }
 cs[n++]={4,s};return n;
}

int value(State& z,int n){
 int x=n*46,hot=0;
 for(int i=0;i<2;i++){
    int t=z.p[i];
    if(t<=20){hot++;x+=30+(20-t)*3/8;}
    else x+=(23-t)*10;
 }
 for(int i=0;i<2;i++){
    int h=z.h[i],s=z.s[i];
    if(h==3)x+=9-min(8,nearP[s]);
    else if(h==5)x+=hot?max(0,4-nearP[s]): -4;
    else if(h==9)x+=46-nearX[s];
    else x-=min(nearO[s],hot?nearB[s]:nearO[s])/2;
 }
 for(int c:ctrs)if(itemAt(z,c))x+=itemAt(z,c)==3?42:itemAt(z,c)==2?3:(c==19||c==20)?5:3;
 return x;
}
int main(){
 setup();cin>>idx>>goal>>lim>>dir;
 config();mode12=dir/100;
 int stock=idx==2?64:idx==4?32:dir?4:1;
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
 }else if(idx==4&&dir==30){
    for(int a=0;a<4;a++)for(int b=0;b<4;b++){add(4*27+1,4*12+b);add(4*28+1,4*11+b);}
 }else{
  for(int t:floor_)for(int s:floor_)for(int i=0;i<16;i++)add(s*4+i%4,t*4+i/4);
 }
 int base=hist.size();int best=0,bound=-99;int slack=stoi(getenv("WIDTH"));
 for(int t=1;t<=lim;t++){
   nxts.clear();int now=0;
   for(auto it : cur){
     State z=it.z;if(value(z,it.r)<bound-slack)continue;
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
         int score=value(v,count);now=max(score,now);if(score<bound-slack)continue;int loc=hist.size();
         if(loc>=185000000){cerr<<"aborted "<<loc<<endl;return 1;}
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
   cur.swap(nxts);bound=now;
 }
}

