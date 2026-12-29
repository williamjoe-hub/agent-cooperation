// Event-driven cooperative RL planning. The previous discrete simulator supplies pose geometry.
// Each branch schedules one interaction. The second cook finishes its currently
// reserved path in parallel. All collisions and order-dependent interactions
// are checked before including successors. Only action sequences go to skills.
#include "lib/kitchen24.h"
#include <chrono>
#include <cassert>
#include <functional>
#include <unordered_map>
#include <fstream>
constexpr int MAXD=20,MAXT=500;
struct Plan { U v=0;int len=0;
 int cmd(int t)const{return (v>>(3*t))&7;}
 void set(int t,int a){v|=U(a)<<(3*t);}
};
int dst[MAXS][MAXS];
Plan path24[MAXS][MAXS];
vector<int> sites,edges[10];
int bias24[MAXC],cap24=6,aim,stop,roomtype,mask24,style24;
int order24[4]={0,1,2,3};
mt19937 rng;
inline float noise24(){return (rng()>>8)*(1.f/16777216);}
void geometry(){
   for(int c=0;c<W*H;c++)if((board[c]>2||bit[c])&&faces[c].size()){
       sites.push_back(c);
       for(int v:faces[c])edges[board[c]].push_back(v);
   }
   for(int c:floor_)for(int k=0;k<4;k++){
       int s=4*c+k;
       fill(dst[s],dst[s]+MAXS,999);dst[s][s]=0;
       int q[MAXS],n=1;q[0]=s;
       shuffle(order24,order24+4,rng);
       for(int l=0;l<n;l++){
          int u=q[l];int d=dst[s][u];
          if(d>=MAXD-1)continue;
          for(int a:order24){
             int x=nxt[u][a];if(dst[s][x]<999)continue;
             q[n++]=x;dst[s][x]=d+1;auto &p=path24[s][x];p=path24[s][u];p.set(d,a);p.len=d+1;
          }
       }
   }
}
struct Node24{
    State z;
    // i chooses next, the other cook has an outstanding reservation.
    int i,eta,goal,score,prev;
    U plan;
};
struct Option{Node24 n;U path;float rank;int mode;};
struct Prev{int parent;unsigned short startA,startB; U path;};
struct Slot{U key;int best;};
struct BeamEntry{U key;int t,id;};
struct Params24{
   float drop=.178f,cook=.146f,plate=.11f,hand=.062f,waiting=.017f,bench=.106f,adv=.012f,ex=.062f,skew=0;
} prm;
vector<Prev> traces;
vector<Option> queue24[MAXT];
const int HS=1<<20;
Slot prior24[HS];
vector<BeamEntry> uniq24;
int width24;
long long generated,accepted;
string saveName;
int bestAt[MAXT],bestOrders=0;
int bestActions[MAXT];
struct Busy{
 int pos[MAXD+2],s[MAXD+2];
 Busy(const Node24 &p){
   s[0]=p.z.s[1-p.i];pos[0]=s[0]/4;
   for(int j=0;j<p.eta;j++){
      s[j+1]=nxt[s[j]][(p.plan>>(3*j))&7];pos[j+1]=s[j+1]/4;
   }
 }
 inline bool cross(int x,int y,int d)const{
   return y/4==pos[d+1]||(pos[d+1]==x/4&&pos[d]==y/4);
 }
};
int nextTime24=0,seen24[MAXD+2][MAXS];
bool freepath(Plan&ans,int g,int m,int end,int s,int t,Busy&b){
    if(t+dst[s][g]>end||seen24[t][s]==nextTime24)return false;
    if(t>=m){
        auto &p=path24[s][g];ans.v|=p.v<<(3*t);
        for(int d=t+p.len;d<end;d++)ans.set(d,4);
        return true;
    }
    if(t==end)return s==g&&!b.cross(g,g,t);
    seen24[t][s]=nextTime24;
    for(int u=0;u<5;u++){
       int a=u==4?4:order24[u];
       int x=nxt[s][a];
       if((x==s&&a!=4)||t+1+dst[x][g]>end||b.cross(s,x,t)) continue;
       if(freepath(ans,g,m,end,x,t+1,b)){ans.set(t,a);return true;}
    }
    return false;
}
int schedule24(const Node24& p,int g,int delay,Busy&b,Plan&res){
    int s=p.z.s[p.i];
    int start=max(dst[s][g],delay-1);
    if(start>=MAXD)return -1;
    auto q=path24[s][g];
    for(int t=q.len;t<start;t++)q.set(t,4);
    q.set(start,5);q.len=start+1;
    int v=s;
    for(int t=0;t<min(q.len,p.eta);t++){
        int x=nxt[v][q.cmd(t)];
        if(b.cross(v,x,t)){
            for(int e=start;e<=min(MAXD-1,start+3);e++){
               if(e<p.eta && b.pos[e+1]==g/4)continue;
               ++nextTime24;
               res={0,e+1};
               if(freepath(res,g,p.eta,e,s,0,b)){res.set(e,5);return e+1;}
            }
            return -1;
        }
        v=x;
    }
    res=q;return q.len;
}
inline bool execute24(State&z,int i,int& orders){
    int c=mate[z.s[i]];auto&h=z.h[i];
    switch(board[c]){
      case 4:if(h!=1)return false;h=3;break;
      case 6:if(h!=1)return false;h=5;break;
      case 7:if(h!=9)return false;h=1;orders++;break;
      case 8:{
         auto& p=z.p[potAt(c)];
         if(h==3&&p>20){p--;h=1;}
         else if(h==5&&!p){h=9;p=23;}
         else return false;
         break;
      }
      case 2:{
         int item=itemAt(z,c);
         if(h==1){
            if(!item)return false;
            h=item==1?3:item==2?5:9;z.items&=~(bit[c]*3u);
         }else{
            if(item)return false;
            z.items|=bit[c]*(h==3?1:h==5?2:3);h=1;
         }
         break;
      }
      default:return false;
    }
    return true;
}
inline void tick24(State&z,int d){
    for(auto&v:z.p)if(v<=20)v=v>d?v-d:0;
}
inline U identity24(const Node24& n){
   State z=n.z;
   z.s[1-n.i]=n.goal;
   // Full key uses 34 bits of poses, hands and pots and up to 22 shelf bits.
   return pack(z)|(U(n.eta)<<56)|(U(n.i)<<61);
}
inline float potential24(const Node24&n,int t){
    const auto&z=n.z;
    float v=n.score;
    int free=0,engaged=0,eta=35,on=0,pl=0;
    for(int j=0;j<np;j++){
       int p=z.p[j];
       if(p>20){v+=(23-p)*prm.drop;free+=p-20;}
       else{v+=3*prm.drop+prm.cook*(20-p)*.05f;engaged++;eta=min(eta,p);}
    }
    int heldP=(z.h[0]==5)+(z.h[1]==5);
    float distanceCost=0;
    for(int j=0;j<(int)ctrs.size();j++){
       int c=ctrs[j];int h=itemAt(z,c);if(!h)continue;
       if(h==1){on++;v+=prm.bench+prm.skew*bias24[c];}
       if(h==2){pl++;v+=prm.plate*.68f;}
       if(h==3)v+=.91f-prm.adv*cost[c][goals[0]];
    }
    for(int j=0;j<=1;j++){
       int s=z.s[j],h=z.h[j],d=40;
       if(h==9)v+=.986f-prm.adv*nearX[s];
       else if(h==3){
          on++;
          for(int p=0;p<np;p++)if(z.p[p]>20)d=min(d,reach[pots[p]][s]);
          for(int c:ctrs)if(!itemAt(z,c))d=min(d,reach[c][s]+2);
          v+=prm.drop-prm.hand-prm.adv*min(13,d);
       }else if(h==5){
          pl++;
          for(int p=0;p<np;p++)if(z.p[p]<=20)d=min(d,max(reach[pots[p]][s],int(z.p[p])));
          if(d>20)d=min(d,nearR[s]+2);
          v+=prm.plate-prm.adv*.64f*min(17,d);
       }else{
          d=nearO[s];
          if(engaged>heldP||!free)d=min(d,nearB[s]+max(0,eta-10)/5);
          for(int c:ctrs)if(itemAt(z,c))d=min(d,reach[c][s]+1);
          v-=prm.adv*.82f*min(d,15);
       }
    }
    v-=.06f*max(0,on-max(free,1))+.074f*max(0,pl-engaged);
    if(n.eta>0)v-=prm.waiting*n.eta*.34f;
    if(t>stop-36)v+=.01f*(t-stop+36)*n.score;
    return v+noise24()*prm.ex;
}
#include "price24.h"
inline void add24(int t,const Node24& n,U packedPath,int mode){
    if(t>stop)return;
    generated++;
    U key=identity24(n);U hash=hash64(key);auto&x=prior24[hash&(HS-1)];
    int rank=n.score*512-t;
    if(x.key==key&&x.best>=rank)return;
    auto& list=queue24[t];auto& y=uniq24[(hash>>20)&(uniq24.size()-1)];
    if(y.t==t+1&&y.key==key){
        auto&v=list[y.id];
        if(v.n.score>=n.score)return;
        v={n,packedPath,valuePrice(n,t),mode};return;
    }
    if((int)list.size()>=width24*16)return;
    y={key,t+1,int(list.size())};
    list.push_back({n,packedPath,valuePrice(n,t),mode});
}
inline void record24(int index,int t,int count){
    if(bestAt[count]&&bestAt[count]<=t)return;
    bestAt[count]=t;
    vector<int> hist;
    while(index>=0){hist.push_back(index);index=traces[index].parent;}
    reverse(hist.begin(),hist.end());
    auto root=traces[hist[0]];
    string actions[2];for(int id:hist){
       auto&u=traces[id];if(u.parent<0)continue;
       int i=u.path>>63, d=(u.path>>57)&31;
       for(int j=0;j<d;j++)actions[i]+=char('0'+((u.path>>(3*j))&7));
    }
    if((int)actions[0].size()<t||(int)actions[1].size()<t)abort();
    ofstream out(saveName,ios::app);
    out<<count<<" "<<t<<" "<<root.startA<<" "<<root.startB<<" ";
    for(int j=0;j<t;j++)out<<actions[0][j]<<actions[1][j];out<<endl;
    cout<<count<<"@"<<t<<" "<<flush;
}


constexpr int E_IDLE=499;
void expand24(const Node24&p,int t){
    int i=p.i,o=1-i,m=p.eta;
    Busy busy(p);
    int h=p.z.h[i];
    State after=p.z;
    if(m){
        tick24(after,m-1);
        after.s[o]=p.goal;
        int fake=0;
        if(!execute24(after,o,fake))return;
        tick24(after,1);
    }
    // If an empty hand is waiting for an incoming transfer, walk to an
    // empty shelf now. The next interaction can then occur on the very
    // step the other player drops the ingredient.
    if(m>0&& (h==1||h==3||h==5) && (mask24&8)){
        int nh=after.h[o];
        bool join=(h==1&&(nh==3||nh==5||nh==9)&&edges[2].size())||
                  (h==3&&nh==9)||(h==5&&p.z.h[o]==3);
        if(join){
           auto aim24=[&](int g){
              int c=mate[g];
              if(board[c]==2){
                  if(itemAt(after,c)||g/4==p.goal/4)return;
                  if(relay&&feeder[p.z.s[i]])return;
                  if(roomtype==9&&g/4%W<4)return;
              }
              int s=p.z.s[i];if(dst[s][g]>=MAXD)return;
              Plan plan;
              int d=schedule24(p,g,1,busy,plan);
              if(d<=0)return;
              int u=s;
              U history=0;
              for(int j=0;j<m;j++){
                 int a=j<d-1?plan.cmd(j):4;
                 int v=nxt[u][a];
                 if(busy.cross(u,v,j))return;
                 history|=U(a)<<(3*j);u=v;
              }
              history|=(U(m)<<57)|(U(i)<<63);
              State z=after;z.s[i]=u;
              Node24 q{z,o,0,u,p.score+(p.z.h[o]==9&&mate[p.goal]==goals[0]),p.prev,0};
              add24(t+m,q,history,1);
           };
           if(h==1){for(int g:edges[2])aim24(g);}
           else for(int g:edges[8])aim24(g);
        }
    }
    auto attempt=[&](int g){
        int c=mate[g],start=1;
        if(board[c]==8){
            int u=potAt(c);
            if(h==3){
               if(p.z.p[u]<=20&&after.p[u]<=20)return;
               if(p.z.p[u]<=20)start=m+(i==0);
            }else if(h==5){
               if(after.p[u]>20&&p.z.p[u]>20)return;
               start=p.z.p[u]<=20?1+p.z.p[u]:m+int(after.p[u])+1;
            }else return;
        }else if(board[c]==2){
            int u=itemAt(p.z,c),v=itemAt(after,c);
            if((h==1)==(u==0)){
                if((h==1)==(v==0))return;
                start=m+(i==0);
            }
        }
        Plan plan;
        int d=schedule24(p,g,start,busy,plan);
        if(d<=0||d>19)return;
        // The second event may need to wait for a complementary interaction.
        if(d>=m&&m){
            int ff=0;
            State projected=after;
            tick24(projected,max(0,d-m-1));projected.s[i]=g;
            if((d>m||i==1)&&!execute24(projected,i,ff))return;
        }
        U history=plan.v|(U(d)<<57)|(U(i)<<63);
        if(m==0){
            Node24 a=p;a.goal=g;a.eta=d;a.plan=plan.v;a.i=o;
            a.prev=traces.size();traces.push_back({p.prev,0,0,history});
            expand24(a,t);return;
        }
        int n=min(d,m);
        State z=p.z;tick24(z,n-1);
        z.s[o]=busy.s[n];for(int a=0;a<n;a++)z.s[i]=nxt[z.s[i]][plan.cmd(a)];
        int orders=p.score;
        if((i==0?d:m)==n&&!execute24(z,0,orders))return;
        if((i==1?d:m)==n&&!execute24(z,1,orders))return;
        tick24(z,1);
        Node24 q{z,0,0,0,orders,p.prev,0};
        if(d>m){q.i=o;q.eta=d-m;q.plan=plan.v>>(3*m);q.goal=g;}
        else if(d<m){q.i=i;q.eta=m-d;q.plan=p.plan>>(3*d);q.goal=p.goal;}
        else {q.i=(orders+t)&1;q.goal=z.s[1-q.i];}
        add24(t+n,q,history,0);
    };
    if(h==1){
        for(int g:edges[4])attempt(g);
        for(int g:edges[6])attempt(g);
        for(int g:edges[2])if((itemAt(p.z,mate[g])||itemAt(after,mate[g]))&&(!relay||!feeder[p.z.s[i]]))attempt(g);
    }else if(h==3||h==5){
        for(int g:edges[8])attempt(g);
        if((h==3||mask24&1||feeder[p.z.s[i]])&&(!relay||feeder[p.z.s[i]])){
            for(int g:edges[2]){
                int c=mate[g];
                if(roomtype==9&&h==3&&g/4%W>=6&&!(mask24&4))continue;
                if(roomtype==9&&h==3&&c%W==3&&g/4%W!=2&&!(mask24&4))continue;
                if(roomtype==7&&g/4%W>4&&!(mask24&4))continue;
                if(roomtype==4&&h==3&&g/4<16&&!(mask24&4))continue;
                if(roomtype==8&&h==3&&c/W<2&&!(mask24&4))continue;
                attempt(g);
            }
        }
    }else{
        for(int g:edges[7])attempt(g);
        if(mask24&2)for(int g:edges[2])attempt(g);
    }
}
int main(int argc,char**argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    setup();
    // temporary training parameters: width, layout, target, horizon, seed, shelf flags, search style
    int seed24;
    cin>>width24>>roomtype>>aim>>stop>>seed24>>mask24>>style24;
    int cabinets;
    cin>>cabinets;
    ctrs.clear();memset(bit,0,sizeof bit);
    for(int i=0;i<cabinets;i++){
        int c;cin>>c;assert(c>0&&board[c]==2&&i<11);
        ctrs.push_back(c);bit[c]=1<<(2*i);
        bias24[c]=min(10,gap[c]);
    }
    int count=0;cin>>count;
    assert(count>0);
    vector<array<int,2>> starts;
    for(int i=0;i<count;i++){int s,q;cin>>s>>q;starts.push_back({s,q});}
    cin>>prm.drop>>prm.cook>>prm.plate>>prm.hand>>prm.waiting>>prm.bench>>prm.adv>>prm.ex>>prm.skew;
    initPrice();saveName=argv[1];
    rng.seed(seed24);geometry();
    auto start=chrono::steady_clock::now();
    for(int c:floor_)for(int i=0;i<4;i++)nearR[4*c+i]=distanceTo(4*c+i,ctrs);
    uniq24.resize(1<<19);
    traces.reserve(width24*stop*2);
    for(auto entry:starts){
        int s=entry[0],q=entry[1];
        State z{0,{(uint16_t)s,(uint16_t)q},{1,1},{23,23}};
        int id=traces.size();
        traces.push_back({-1,z.s[0],z.s[1],0});
        for(int i=0;i<2;i++)expand24({z,i,0,z.s[1-i],0,id,0},0);
    }
    for(int t=1;t<=stop;t++){
        auto&cur=queue24[t];int size=cur.size();
        if(!size)continue;
        auto cmp=[](const Option&a,const Option&b){return a.rank>b.rank;};
        // Keep a Pareto-width beam. Entry time of the last free hand may drift
        // relative to the delivery cycle, so equality is checked across layers.
        if(size>width24){
           nth_element(cur.begin(),cur.begin()+width24,cur.end(),cmp);
           cur.resize(width24);
        }
        sort(cur.begin(),cur.end(),cmp);
        for(auto &choice:cur){
            Node24 p=choice.n;U key=identity24(p);
            Slot&x=prior24[hash64(key)&(HS-1)];
            int val=p.score*512-t;
            if(x.key==key&&x.best>=val)continue;
            x={key,val};accepted++;
            p.prev=traces.size();
            traces.push_back({choice.n.prev,0,0,choice.path});
            if(p.score>bestOrders){bestOrders=p.score;record24(p.prev,t,p.score);}
            if(bestOrders>=aim)break;
            expand24(p,t);
        }
        vector<Option>().swap(cur);
        if(bestOrders>=aim)break;
    }
    cout<<"nodes "<<accepted<<" generated "<<generated<<" histories "<<traces.size()<<" seconds "<<chrono::duration<double>(chrono::steady_clock::now()-start).count()<<endl;
}

