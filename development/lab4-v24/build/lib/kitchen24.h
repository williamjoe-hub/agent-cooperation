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

