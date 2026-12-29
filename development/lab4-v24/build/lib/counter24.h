// Offline training environment. The V6 simulator reads only a public board.
#define REACTION_LIB
#include "counter24.cpp"
#include <chrono>
#include <cassert>
#include <numeric>
int firstStep[MAXC][MAXS],oReach[MAXS],bReach[MAXS],xReach[MAXS];
float pcost[MAXC];
bool isRing;
vector<pair<int,int>> starts;
bool cells24=false;
struct Peer {
    int H1,H2;
    float a[118][96]={},b[96]={},c[96][64]={},d[64]={},e[64][24]={},f[24]={};
    float tmp,noise;
    void load(istream &in) {
        in>>H1>>H2>>tmp>>noise;
        assert(H1<=96&&H2<=64&&H1>=32);
        for(auto&r:a)for(int i=0;i<H1;i++)in>>r[i];
        for(int i=0;i<H1;i++)in>>b[i];
        for(int i=0;i<H1;i++)for(int j=0;j<H2;j++)in>>c[i][j];
        for(int i=0;i<H2;i++)in>>d[i];
        for(int i=0;i<H2;i++)for(int j=0;j<22;j++)in>>e[i][j];
        for(int i=0;i<22;i++)in>>f[i];
    }
    int sample(const State&z,int t,float temp,float explore,float *probs=nullptr)const{
        if(randf()<explore)return gen()%5;
        int s=z.s[1],q=z.s[0],h=z.h[1],g=z.h[0],u=z.p[0],v=np==2?z.p[1]:24;
        int lo=np==2?min(u,v):u,hi=np==2?max(u,v):u;
        int on=0,pl=0,n=0,ct[4],mat[4];
        for(uint32_t it=z.items;it;it>>=8){ct[n]=it&127;mat[n]=(it&128)?5:3;(it&128?pl:on)++;n++;}
        float X[120]={};
        int j=0;auto put=[&](float x){X[j++]=x;};
        put(!ownRole);put(0);put(0);put(isRing);put(t>365);
        for(int x:{h,g})for(int y:{1,3,5,9})put(x==y);
        for(int x:{u,v}){for(int y:{0,21,22,23})put(x==y);put(x<=20);put(min(20,x)*.05f);}
        int need=max(0,u-20)+(np>1?max(0,v-20):0);
        put(on/3.f); put(on>=2);put(pl>0);put(0);put(n*.2f);put(need!=0);put(lo<=20);
        put(0);put(0);put(0);put(on+(g==3)>=need);put(((u<=20)+(v<=20))*.5f);
        put(g==1);put(need/6.f);put(lo/23.f);
        for(int m=0;m<4;m++)put(nxt[s][m]/4==q/4);
        for(int m=0;m<4;m++)put(nxt[s][m]/4!=s/4);
        auto metric=[&](int f){return cells24?gcost[s][f].distance*.1f:float(reach[f][s]);};
        auto nearest24=[&](const vector<int>&targets){
            int best=-1;float low=1.e5;
            for(int c:targets)if(metric(c)<low){low=metric(c);best=c;}
            return best;
        };
        int M[22]={0,1,2,3,4,5},k=6;
        auto add=[&](int x){
            int m=x<0?-1:(cells24?gcost[s][x].action:firstStep[x][s]);M[k++]=m;put(m>=0);put(x<0?0:metric(x)/12.f);put(m==5);put(m>=0&&m<4&&nxt[s][m]/4==q/4);
        };
        add(nearest24(onions));add(nearest24(plates));add(nearest24(goals));
        for(int x:{3,5,9}){
            int a=-1; float best=INF;
            for(int i=0;i<n;i++)if(mat[i]==x&&metric(ct[i])<best){a=ct[i];best=metric(a);}
            add(a);
        }
        int nearest=-1;float val=INF;
        for(int x:counters)if(metric(x)<val&&get(z.items,x)==1)nearest=x,val=metric(x);
        add(nearest);add(-1);add(-1);
        for(int m=0;m<7;m++){
            int a=-1;float best=1e6;
            for(int i=0;i<np;i++){
                int x=pots[i],p=z.p[i],d=reach[x][s];
                if((m<3)!=(p>20)||d==INF)continue;
                float score=metric(x)+(m==1?5*(p-21):m==2?7*(p-21)+1.5f*pcost[x]:m==4?.2f*p:m==5?.1f*p:m==6?max(0,p+1-d)+.1f*p:0);
                if(score<best)a=x,best=score;
            }
            add(a);
        }
        for(int pos:{s,q}){
            int trip=99;
            for(int pi=0;pi<np;pi++)if(z.p[pi]<=20){
                int p=pots[pi];
                for(int x:plates)trip=min(trip,reach[x][pos]+cost[x][p]);
                for(int i=0;i<n;i++)if(mat[i]==5)trip=min(trip,reach[ct[i]][pos]+cost[ct[i]][p]);
            }
            put(min(20,trip)*.05f);put(trip<=lo);put(trip+5<=lo);
        }
        assert(j==118&&k==22);
        float h1[96],h2[64],logit[24];
        memcpy(h1,b,sizeof b);memcpy(h2,d,sizeof d);memcpy(logit,f,sizeof f);
        for(int i=0;i<118;i++)if(X[i])for(int l=0;l<96;l++)h1[l]+=X[i]*a[i][l];
        for(int i=0;i<H1;i++)if(h1[i]>0)for(int l=0;l<64;l++)h2[l]+=h1[i]*c[i][l];
        for(int i=0;i<H2;i++)if(h2[i]>0)for(int l=0;l<24;l++)logit[l]+=h2[i]*e[i][l];
        float mx=-1e8,acc=0;
        for(int i=0;i<22;i++){if(i<6&&i!=4)logit[i]-=2.7f;if(M[i]<0)logit[i]=-1e6;mx=max(mx,logit[i]);}
        for(int i=0;i<22;i++){acc+=expf(max(-30.f,(logit[i]-mx)/temp));logit[i]=acc;}
        if(probs){
            for(int j=0;j<22;j++)if(M[j]>=0)probs[M[j]]+=(logit[j]-(j?logit[j-1]:0))/acc;
            return -1;
        }
        float at=randf()*acc;
        for(int i=0;i<22;i++)if(logit[i]>at&&M[i]>=0)return M[i];
        return 4;
    }
};
Peer bank[16];
int peers;
void prepare(){
    setup();initGreedy();
    cin>>isRing;
    int l;cin>>l;starts.resize(l);for(auto&e:starts)cin>>e.first>>e.second;
    for(int x:pots){cin>>pcost[x];}
    for(int c:floor_)for(int s=4*c;s<4*c+4;s++){
        for(int x=0;x<W*H;x++)cin>>firstStep[x][s];
        auto pick=[&](const vector<int>&a){
            int x=-1,b=INF;
            for(int p:a)if(reach[p][s]<b)b=reach[p][s],x=p;
            return x;
        };
        oReach[s]=pick(onions);bReach[s]=pick(plates);xReach[s]=pick(goals);
        assert(min({nearO[s],nearB[s],nearP[s]})<INF);
    }
}
void clearBoard(){
    floor_.clear();onions.clear();plates.clear();pots.clear();goals.clear();ctrs.clear();counters.clear();bridges.clear();relay=false;
    for(int x=0;x<MAXC;x++)faces[x].clear();
    memset(bit,0,sizeof bit);memset(board,0,sizeof board);memset(useful,0,sizeof useful);
}
struct Contender{
    int who;float temp,noise;
    void start(int selected=-1){
        who=selected>=0?selected:int(gen()%(peers+2));style=gen()%3;
        if(who<peers){
            temp=bank[who].tmp*(.72f+.62f*randf());noise=bank[who].noise*(.48f+1.45f*randf());
        }else{temp=1;noise=.025f+.095f*randf();}
    }
    int act(const State&z,int t){
        if(who<peers)return bank[who].sample(z,t,temp,noise);
        int a=intent(z);
        if(randf()<noise)return gen()%5;
        if(a<0)return randf()<(a==-1?.15f:.23f)?gen()%5:4;
        return a;
    }
};

