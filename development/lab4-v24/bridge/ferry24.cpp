// Offline co-design of queue release, shelf choice and partner arrival estimates.
// Candidate policies see only items, timers, relative poses and legal kitchen geometry.
#include "peer22.h"
#include <random>
#include <chrono>
#include <algorithm>
#include <iomanip>
#include <numeric>
using namespace std;
constexpr int F24=20;
using Rule24=array<float,F24>;
int O24,B24,G24;
float workload24[2],assets24[2];
bool bridge24[MAXC];
void board24(string name){
    ifstream f(name+".in");assert(f.good());
    auto*prev=cin.rdbuf(f.rdbuf());cin.clear();clearBoard();prepare();assert(cin.good());
    cin.rdbuf(prev);cin.clear();
    O24=onions[0];B24=plates[0];G24=goals[0];assert(np==2);
    memset(bridge24,0,sizeof bridge24);for(int c:bridges)bridge24[c]=true;
    for(int j=0;j<2;j++){
        int p=pots[j];
        auto via=[&](int a){
            float v=10000;
            for(int c:bridges)v=min(v,max(cost[a][c],cost[c][p])+.25f*(cost[a][c]+cost[c][p]));
            return v;
        };
        assets24[j]=via(B24)+cost[p][G24];
        workload24[j]=3*via(O24)+assets24[j];
    }
}
struct Relay24 {
    State prev{};
    int reserved=-1,quiet=0,same=0,hand=0,sluggish=0;
    int supply(const State&z,int t,const Rule24&f,bool reg){
        int s=z.s[0],q=z.s[1],h=z.h[0],v=z.h[1],u=z.p[0],w=z.p[1];
        int countO=(v==3),countB=(v==5),open[2]={max(0,u-20),max(0,w-20)};
        int need=open[0]+open[1],hot=(u<=20)+(w<=20);
        for(int c:bridges){
            int a=get(z.items,c);
            countO+=a==3;countB+=a==5;
        }
        int credit=6-need+countO-3*countB;
        bool shorttime=(t>=360&&hot>countB);
        int threshold=int(round(f[0]));
        bool urge=hot>countB&&(min(u,w)<=f[1]||shorttime);
        bool due=credit>=threshold||urge;
        if(h==1){
            bool bowl=due&&(hot>countB||credit>=5);
            if(need==0&&countB<hot)bowl=true;
            if(v==5&&quiet>=12&&need>countO&&hot==0)bowl=false;
            int act=firstStep[bowl?B24:O24][s];
            if(!bowl&&act==5&&(countO>=int(round(f[2]))||(need<=countO&&v!=5)))return 4;
            return act;
        }
        if(h==3&&(countO>=int(round(f[2]))||(need<=countO&&v!=5&&v!=9))&&hand<16)return 4;
        if(h==5&&hot==0&&hand<int(round(f[3]))&&!shorttime)return 4;
        bool nextB=h==3&&(credit+1>=threshold||(hot>countB&&min(u,w)<=f[1]+5));
        int src=nextB?B24:O24;
        // Project already committed items through the most advanced raw pot.
        int rc[2]={open[0],open[1]};
        int target=0;
        float best=1.e8f;
        if(h==3){
            int last=-1;
            for(int l=0;l<=countO;l++){
                float low=1.e8f;int use=-1;
                for(int j=0;j<2;j++)if(rc[j]){
                    float v=f[4]*(rc[j]-1)+f[5]*workload24[j]+f[19]*reach[pots[j]][q];
                    if(v<low)low=v,use=j;
                }
                if(use<0){target=(u<w?0:1);break;}
                target=use;
                if(l<countO)rc[use]--;
                last=use;
            }
        }else{
            float low=1.e8f;
            for(int j=0;j<2;j++){
                float v=z.p[j]+f[4]*.5f*open[j]+.1f*cost[pots[j]][G24];
                if(v<low)low=v,target=j;
            }
        }
        int p=pots[target],slot=-1;
        int tag=(h==5?12+target:6+3*target+(nextB?2:int(countO>0)));
        for(int j=0;j<int(bridges.size());j++){
            int c=bridges[j];if(get(z.items,c)!=1)continue;
            int ds=reach[c][s],dq=reach[c][q],after=cost[c][p],ret=cost[c][src];
            float value;
            if(!reg){
                value=abs(j-f[tag])+f[14]*dq+f[15]*ds+f[16]*ret+f[17]*after+f[18]*abs(ds-dq);
            }else{
                float approach=float(v==9||v==5?cost[G24][c]:dq);
                int idx=h==5?10:6;
                value=f[idx]*ds+f[idx+1]*ret+f[idx+2]*after+f[idx+3]*approach;
                value+=f[14]*max(ds,dq)+f[15]*abs(ds-dq)+f[16]*max(ds+ret,dq+after)+f[17]*cost[c][G24]+f[18]*max(ret,after);
            }
            if(value<best)best=value,slot=c;
        }
        return slot>=0?firstStep[slot][s]:4;
    }
    int cook(const State&z,int t,const Rule24&f){
        int s=z.s[0],q=z.s[1],h=z.h[0],v=z.h[1],u=z.p[0],w=z.p[1];
        bool raw=max(u,w)>20,hot=min(u,w)<=20;
        if(h==9)return firstStep[G24][s];
        int target=-1;
        float best=1.e9f;
        if(h==3||h==5){
            for(int j=0;j<2;j++)if((z.p[j]>20)==(h==3)){
                int p=pots[j],timer=z.p[j],d=reach[p][s];
                float value;
                if(h==3)value=d+f[0]*(timer-21)+f[1]*workload24[j]+f[2]*assets24[j]+f[3]*(j!=reserved);
                else value=max(d,timer+1)+f[4]*cost[p][G24]+f[5]*timer;
                if(value<best)best=value,target=p;
            }
            if(target>=0)return firstStep[target][s];
            // Keep spare items away from the primary handoff slots.
            for(int c:counters)if(get(z.items,c)==1&&!bridge24[c]&&reach[c][s]<best)best=reach[c][s],target=c;
            return target<0?4:firstStep[target][s];
        }
        int free=-1,n=0,on=0,plate=0;
        float dist=1.e8f;
        for(int c:bridges){
            int item=get(z.items,c);
            if(item==1){
                float score=reach[c][q]+f[11]*relay22[c];
                if(score<dist)dist=score,free=c;
            }else{n++;on+=item==3;plate+=item==5;}
        }
        int pending=-1;
        for(int c:counters){
            if(reach[c][s]>=INF)continue;
            int a=get(z.items,c),ready=0;
            if(a==1&&c==free&&(v==3||v==5))a=v,ready=reach[c][q]+1-ownRole;
            if(a==1||(a==3&&!raw)||(a==5&&!hot))continue;
            int d=max(reach[c][s],ready);
            for(int j=0;j<2;j++)if((z.p[j]>20)==(a==3)){
                int p=pots[j],timer=z.p[j],to=cost[c][p];
                float value;
                if(a==3){
                    value=d+f[6]*to+f[0]*(timer-21)+f[1]*workload24[j]+f[2]*assets24[j];
                    if(hot&&plate)value+=f[12];
                }else{
                    value=max(d+to,timer+1)+f[4]*cost[p][G24]+f[5]*timer+f[7];
                    if(t>=365)value-=28;
                    if(raw&&on)value+=f[8]*max(0,timer+1-d-to);
                }
                if(ready)value+=f[9];
                if(bridge24[c])value+=f[10]*cost[c][G24];
                if(value<best)best=value,target=c,pending=j;
            }
        }
        if(target>=0){reserved=pending;return firstStep[target][s];}
        if(n&&quiet>=f[13]&&(!raw||(n>=2&&!hot))){
            for(int c:bridges)if(get(z.items,c)!=1&&reach[c][s]<best)best=reach[c][s],target=c;
            if(target>=0)return firstStep[target][s];
        }
        int src=(!raw||(hot&&min(u,w)<=f[14]&&v!=3))?B24:O24;
        for(int c:bridges)if(get(z.items,c)==1){
            float value=cost[src][c]+f[15]*reach[c][s]+f[16]*reach[c][q]+f[17]*relay22[c]+f[18]*cost[c][G24];
            if(value<best)best=value,target=c;
        }
        if(target<0)return 4;
        int act=firstStep[target][s];return act==5?4:act;
    }
    int act(const State&z,int t,const Rule24&f,bool reg){
        hand=z.h[0]==prev.h[0]?hand+1:0;
        quiet=z.items==prev.items&&z.h[1]==prev.h[1]&&z.h[0]==prev.h[0]&&z.p[0]==prev.p[0]&&z.p[1]==prev.p[1]?quiet+1:0;
        prev=z;
        return feeder[z.s[0]]?supply(z,t,f,reg):cook(z,t,f);
    }
};
struct Eval24 {Rule24 f;float mean,low,total;};
float score24(Rule24 f,int side,int replay,int nseed,bool reg,int who){
    gen.seed(177177+replay*111+who*1207+side*87+nseed*7159);
    ownRole=(replay+nseed+who)%2;
    auto start=starts[gen()%starts.size()];
    int a=start.first,b=start.second;if(bool(feeder[a])!=(side==0))swap(a,b);
    State z={0,{(uint16_t)a,(uint16_t)b},{1,1},{23,23}};
    Contender other;other.start(who);
    if(who>=peers)style=(who-peers)%3;
    Relay24 session;
    int total=0,last=400;
    for(int t=0;t<400;t++){
        int x=session.act(z,t,f,reg),y=other.act(z,t);
        assert(x>=0&&x<6&&y>=0&&y<6);
        int r=dyn(z,x,y);
        if(r)total+=r,last=t;
    }
    return total+.006f*(400-last);
}
int main(int argc,char**argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    tab.clear();tab.shrink_to_fit();seen.clear();seen.shrink_to_fit();
    string family=argv[1];int side=atoi(argv[2]),reg=atoi(argv[3]),count=atoi(argv[4]),rounds=atoi(argv[5]),nseed=atoi(argv[6]),rule=atoi(argv[7]);
    ifstream input("ferry_pool.in");input>>peers;assert(peers>0&&peers<=8);
    for(int j=0;j<peers;j++)bank[j].load(input);
    Rule24 lo,hi;
    if(side==0){
        lo={3,-1,1,1,.5f,-.4f,0,0,0,0,0,0,0,0,-.08f,-.02f,-.05f,-.05f,-.12f,-.1f};
        hi={6,18,3,20,9,.85f,6,6,6,6,6,6,6,6,.33f,.45f,.4f,.4f,.18f,.8f};
        if(reg){
            for(int j=6;j<14;j++)lo[j]=-.2f,hi[j]=2.2f;
            for(int j=14;j<19;j++)lo[j]=-.4f,hi[j]=1.1f;
        }
    }else{
        lo={.5f,-.6f,-.5f,-1,0,-.3f,.4f,-20,-.2f,-3,-.5f,-.2f,-5,0,-1,0,-.2f,-.6f,-.3f,0};
        hi={10,.6f,.9f,4,1.5f,.8f,2,3,2,4,.5f,.35f,4,35,19,.9f,.45f,1.5f,.4f,1};
    }
    mt19937 rng(724111+nseed);normal_distribution<float>normal;uniform_real_distribution<float>uniform;
    Rule24 mu{},sd{};
    for(int j=0;j<F24;j++)mu[j]=.5f*(lo[j]+hi[j]),sd[j]=.4f*(hi[j]-lo[j]);
    auto start=chrono::steady_clock::now();
    vector<Eval24> last;
    for(int genid=0;genid<rounds;genid++){
        vector<Eval24> vec(count);
        for(int j=0;j<count;j++){
            for(int k=0;k<F24;k++){
                float x=genid==0||j<count/8?lo[k]+(hi[k]-lo[k])*uniform(rng):mu[k]+sd[k]*normal(rng);
                vec[j].f[k]=clamp(x,lo[k],hi[k]);
            }
            if(!last.empty()&&j>=count-5)vec[j].f=last[count-1-j].f;
        }
        int batch=family=="8"?2:6;
        int first=rule==1?peers:0,end=rule==2?peers:peers+3;
        for(auto&v:vec)v.mean=0,v.low=0;
        for(int j=0;j<batch;j++){
            board24("ferry"+(family=="8"?string("8"):string("h")+to_string((genid*3+j)%16)));
            for(int w=first;w<end;w++)for(auto&v:vec){
                float g=score24(v.f,side,genid*batch+j,nseed,reg,w);
                v.mean+=g;
                v.low+=max(0.f,6-g);
            }
        }
        for(auto&v:vec)v.total=(v.mean-.33f*v.low)/(batch*(end-first));
        sort(vec.begin(),vec.end(),[](auto&a,auto&b){return a.total>b.total;});
        int keep=max(6,count/5);
        for(int k=0;k<F24;k++){
            float mean=0,dev=0;
            for(int j=0;j<keep;j++)mean+=vec[j].f[k]/keep;
            for(int j=0;j<keep;j++){float x=vec[j].f[k]-mean;dev+=x*x/keep;}
            mu[k]=.3f*mu[k]+.7f*mean;
            sd[k]=max(.07f*(hi[k]-lo[k]),.25f*sd[k]+.75f*sqrtf(dev));
        }
        float wall=chrono::duration<float>(chrono::steady_clock::now()-start).count();
        cerr<<"gen "<<genid<<" best "<<vec[0].total<<" top "<<vec[keep-1].total<<" med "<<vec[count/2].total<<" elapsed "<<wall<<endl;
        for(int r=0;r<5;r++){
            cout<<genid<<" "<<r<<" "<<vec[r].total;
            for(float v:vec[r].f)cout<<" "<<setprecision(8)<<v;
            cout<<endl;
        }
        last=vec;
    }
}
