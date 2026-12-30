// Offline model-based dynamic programming against stochastic observable behaviors.
// Only actions keyed by map geometry and observable state are exported.
#define REACTION_LIB
#include "counter24.cpp"
#include <chrono>
#include <iomanip>
#include <cassert>
#include <numeric>
#include <utility>
#include <bitset>
using namespace std;
using Clock=chrono::steady_clock;
auto begun=Clock::now();
double elapsed(){return chrono::duration<double>(Clock::now()-begun).count();}
struct Input{U id;int step,role;};
struct Vertex{State z;float p[6];float v;int hits=0,count=0,best=-1;};
struct Edge{int child[6];float r;};
struct List{int lo; unsigned mask;};
struct Export{U code;int action,n;};
static int sideFilter=0,variant26=0;
static int budget,modeRule,maxItems,extendFlags;
static float rewardRate,discount,discountMiss;
int canonical[MAXS];
vector<Vertex> bank;
vector<int> slot,start,origin,age;
vector<int> baselineTraj;
vector<pair<int,int>> handoffState;
static int scarcity=0;
static float cutoffLoss=.5f, bias1=.333333333f;
static int tweak=0;

int mask;
inline State decodeState(U key){
    State z{};z.items=key>>34;z.s[0]=(key>>25)&511;z.s[1]=(key>>16)&511;
    z.h[0]=((key>>13)&7)*2+1;z.h[1]=((key>>10)&7)*2+1;
    z.p[0]=(key>>5)&31;z.p[1]=key&31;
    return z;
}
inline U key(const State &z){
    State y=z;y.s[0]=canonical[z.s[0]];
    return code(y);
}
inline int locate(U val){
    int i=hash64(val)&mask;
    while(slot[i]&&key(bank[slot[i]].z)!=val)i=(i+1)&mask;
    return i;
}
inline int findId(const State &z){return z.items>=16777216?0:slot[locate(key(z))];}
inline int draw(const float*p,float u){
    for(int b=0;b<5;b++){if(u<p[b])return b;u-=p[b];}return 5;
}
void forecast(const State &z,float*p){
    for(int b=0;b<6;b++)p[b]=0;
    for(int k=0;k<3;k++){
        float w=(modeRule<3)?(k==modeRule):modeRule==3?1.f/3:modeRule==4?(k==1?0:.5f):modeRule==5?(k==2?0:.5f):modeRule==6?(k==0?0:.5f):(.16f+.52f*(k==modeRule-7));
        if(modeRule==12)w=k==1?bias1:(1.f-bias1)*.5f;
        if(!w)continue;
        style=k;int b=intent(z);
        float s=(k==0?.05f:k==1?.035f:.025f);
        if(b<0)s+=(1-s)*(b==-1?.15f:k==2?.10f:.25f);
        for(int a=0;a<5;a++)p[a]+=.20f*s*w;
        p[b<0?4:b]+=(1-s)*w;
    }
}
inline int addState(State z){
    if(z.items>=16777216)return 0;
    U val=key(z);
    int k=locate(val);
    if(slot[k])return slot[k];
    int id=bank.size(); if(id>budget)return 0;
    slot[k]=id;
    Vertex v{};v.z=z;v.v=evaluate(z);forecast(z,v.p);bank.push_back(v);
    return id;
}
inline unsigned legal(const State& z){
    int s=z.s[0],h=z.h[0],q=z.s[1],g=z.h[1];
    bool need=z.p[0]>20||(np>1&&z.p[1]>20),cook=z.p[0]<=20||(np>1&&z.p[1]<=20);
    unsigned todo=16;
    auto touch=[&](int c,bool turn){
        if(board[c]!=2){
            if((extendFlags&8)&&board[c]==8&&h==3&&z.p[potAt(c)]==0&&g==5&&ownRole==1)return true;
            return valid(z,0,c,turn);
        }
        if(get(z.items,c)!=1)return h==1;
        if(h==1)return (ownRole||turn)&&mate[q]==c&&g!=1;
        if(z.items>>(8*maxItems))return false;
        if(variant26==1&&W==9&&H==5&&c!=11&&c!=15&&c!=18&&c!=27&&c!=38&&c!=42)return false;
        if(variant26==2&&W==9&&H==5&&c!=11&&c!=15)return false;
        if(variant26==3&&W==8&&H==5&&(c<18||c>21))return false;
        if(variant26==4&&W==7&&H==7&&(c%W<2||c%W>4))return false;
        if(relay)return find(bridges.begin(),bridges.end(),c)!=bridges.end() && (h!=9||extendFlags&4);
        if(h==3)return useful[c]||!need||nearP[s]<=4||extendFlags&1;
        if(h==5)return !cook||z.h[1]==5||extendFlags&2;
        return !!(extendFlags&4);
    };
    if(touch(mate[s],false)){
        todo|=32;
        if(h==9&&board[mate[s]]==7&&!(extendFlags&8))return 32;
    }
    for(int a=0;a<4;a++){
        int t=nxt[s][a];
        if(t/4!=s/4||(t!=s&&touch(mate[t],true)))todo|=1u<<a;
    }
    return todo;
}
inline int dominant(const Vertex& u){return max_element(u.p,u.p+6)-u.p;}
inline int sample_rule(const State& z,int i,float u){
    style=i;int a=intent(z);
    float s=style==0?.05f:style==1?.035f:.025f;
    if(a<0)s+=(1-s)*(a==-1?.15f:i==2?.1f:.25f);
    if(u<s)return min(4,int((u/s)*5));
    return a<0?4:a;
}
// Seed the Bellman envelope with long paths where both cooks complete frequent orders.
void scaffold(int init,int width,int variation,int bound){
    struct Path{State z; int deliveries,prev,act; float rank,area;};
    vector<Path> beam={{bank[init].z,0,-1,4,0.f,0.f}},buf;
    vector<vector<Path>> links;
    vector<U> seen(1<<18,0);vector<int> where(1<<18,-1);
    for(int t=0;t<400;t++){
        buf.clear();
        for(int i=0;i<int(beam.size());i++){
            auto &old=beam[i];auto x=old.z;
            int b=sample_rule(x,variation,1);
            for(unsigned aa=legal(x);aa;aa&=aa-1){
                int a=__builtin_ctz(aa);State y=x;
                int r=dyn(y,a,b);
                if(y.items>=16777216)continue;
                U code=key(y);int bit=hash64(code)&((1<<18)-1);
                int nc=old.deliveries+r;
                float v=evaluate(y);
                float area=old.area*.99f+v+nc;
                float score=nc+v+.0004f*area+.003f*randf();
                int j=where[bit];
                if(j>=0&&seen[bit]==code&&j<int(buf.size())&&key(buf[j].z)==code){
                    if(buf[j].rank>=score)continue;
                    buf[j]={y,nc,i,a,score,area};
                }else{
                    seen[bit]=code;where[bit]=buf.size();buf.push_back({y,nc,i,a,score,area});
                }
            }
        }
        if(buf.empty())break;
        if(int(buf.size())>width){
            nth_element(buf.begin(),buf.begin()+width,buf.end(),[](auto &a,auto&b){return a.rank>b.rank;});
            buf.resize(width);
        }
        links.push_back(buf);
        beam.swap(buf);
    }
    sort(beam.begin(),beam.end(),[](auto &a,auto &b){return a.rank>b.rank;});
    int bestCount=beam.front().deliveries;
    for(int l=0;l<min(int(beam.size()),bound);l++){
        Path u=beam[l];
        for(int t=int(links.size())-1;t>=0;t--){
            State old=t?links[t-1][u.prev].z:bank[init].z;
            int id=addState(old);
            if(id){bank[id].count+=l?1:40;bank[id].best=u.act;}
            if(t)u=links[t-1][u.prev];
        }
    }
    cout<<" scaffold "<<variation<<" "<<bestCount<<" in "<<bank.size()<<" time "<<elapsed()<<endl;
}
// Three counters previously exceeded the width available in the index.
inline U futureKey(const State& z,int h){
    U v=key(z);
    if(z.items>=65536u){
        unsigned p=z.items;
        int r[3],kinds=0;
        for(int a=0;a<3;a++){
            int elem=p&255,cell=elem%82;
            p>>=8;
            kinds=kinds*3+elem/82;
            int c=0; for(int j=0;j<cell;j++)c+=board[j]==2;
            r[a]=c;
        }
        int tag=65536+27*(r[0]+r[1]*(r[1]-1)/2+r[2]*(r[2]-1)*(r[2]-2)/6)+kinds;
        assert(tag<1048576&&r[0]<r[1]&&r[1]<r[2]);
        v=(v&((1ULL<<34)-1))|(U(tag)<<34);
    }
    return v|(U(h+16)<<54);
}
struct Work{float priority;int id;bool operator<(const Work &q)const{return priority<q.priority;}};
void expand(int target,int phase){
    priority_queue<Work> pq;
    vector<float> priority(target+8,-1e8f);
    vector<bool> done(target+8);
    for(int i=1;i<int(bank.size());i++){
        auto &u=bank[i];
        if(u.hits+u.count==0)continue;
        float v=logf(1+u.hits+u.count*(phase?.21f:1.15f))+.185f*randf();
        pq.push({v,i});priority[i]=v;
    }
    while(pq.size()&&int(bank.size())<target){
        auto w=pq.top();pq.pop();int j=w.id;
        if(done[j])continue;
        done[j]=true;
        auto &u=bank[j];
        float now=evaluate(u.z);
        for(unsigned k=legal(u.z);k;k&=k-1){
            int a=__builtin_ctz(k);bool chosen=u.best==a;
            for(int b=0;b<6;b++){
                float p=u.p[b];
                if(p<(chosen?.001f:phase>=2?.018f:.070f))continue;
                State z=u.z;int r=dyn(z,a,b);
                int v=addState(z);if(!v||v>target||done[v])continue;
                float q=w.priority-(chosen?.095f:.65f)+logf(p)*(chosen?.24f:.55f)+.72f*(evaluate(z)+r-now);
                if(chosen&&p<.1f&&phase)q+=.82f;
                // Reserve some capacity for plausible alternatives whose
                // current score is underestimated just outside the graph.
                if(!chosen&&phase>0&&p>.42f&&(a==5||u.hits>66))q+=.195f;
                if(q>priority[v]){priority[v]=q;pq.push({q,v});}
            }
        }
    }
}
struct Graph{
    int n;
    vector<List> head;
    vector<Edge> edges;
    vector<float> v,w,drop;
    Graph(bool deadline):n(bank.size()),head(n),v(n),w(n){
        edges.reserve(n*4);
        if(deadline)drop.reserve(n*4);
        for(int j=1;j<n;j++){
            auto &u=bank[j];
            v[j]=deadline?.00006f*evaluate(u.z):u.v;
            unsigned cmds=legal(u.z);
            head[j]={int(edges.size()),0};
            for(unsigned rem=cmds;rem;rem&=rem-1){
                int a=__builtin_ctz(rem);float mass=0.f;
                Edge e{};
                for(int b=0;b<6;b++){
                    float p=u.p[b];
                    if(p<=0)continue;
                    State z=u.z;int r=dyn(z,a,b);
                    e.r+=p*r;
                    int id=findId(z);
                    if(!id){
                        mass+=p;
                        if(!deadline)e.r+=p*discount*(evaluate(z)-discountMiss);
                    }
                    e.child[b]=id;
                }
                if(mass>.76f&&e.r<.25f)continue;
                // Reuse stationary advantages away from the end of the round.
                if(deadline&&(tweak&1)&&u.best!=a&&mass>.17f&&e.r<.01f&&u.hits>14)continue;
                head[j].mask|=1u<<a;
                edges.push_back(e);
                if(deadline)drop.push_back(mass);
            }
        }
    }
    inline float value(const Edge& e,const float*p) const{
        const int *c=e.child;
        return (v[c[0]]*p[0]+v[c[1]]*p[1])+(v[c[2]]*p[2]+v[c[3]]*p[3])+(v[c[4]]*p[4]+v[c[5]]*p[5]);
    }
    void approximate(int epochs){
        for(int iter=0;iter<epochs;iter++){
            double avg=0;
            for(int j=1;j<n;j++){
                auto &u=bank[j];
                int q=head[j].lo;
                float top=-1.e5f;int a=-1;
                for(unsigned rem=head[j].mask;rem;rem&=rem-1,++q){
                    auto &e=edges[q];
                    float f=e.r+discount*value(e,u.p);
                    if(f>top){top=f;a=__builtin_ctz(rem);}
                }
                w[j]=a<0?evaluate(u.z)-discountMiss:top-rewardRate;
                if(iter==epochs-1)u.best=a;
            }
            if(iter%8==7){
                for(int j:start)avg+=w[j];
                float b=avg/start.size()+.027;
                for(int j=1;j<n;j++)w[j]-=b;
            }
            v.swap(w);
        }
        for(int j=1;j<n;j++)bank[j].v=v[j];
    }
};

int sampleStart(bool early){
    if(early||origin.empty())return start[gen()%start.size()];
    return origin[gen()%origin.size()];
}
// Replay alternatives from the same states with the actual partner dynamics.
// Roll back the random stream for matched candidate schedules. When one path
// leaks out of our graph, prioritize the branch lip and its successors.
void refresh(int trials,int limit,int pass){
    int revived=0,marked=0;
    for(int i=0;i<trials&&int(bank.size())<limit;i++){
        int j=sampleStart(i%4!=1);
        if(i%4!=0&&!handoffState.empty())j=handoffState[gen()%handoffState.size()].first;
        int g=modeRule<3?modeRule:i%3;
        int delay=gen()%(pass==1?215:370);
        for(int t=0;t<delay&&j&&bank[j].best>=0;t++){
            const auto &u=bank[j];
            State z=u.z;int b=sample_rule(z,g,randf());
            dyn(z,u.best,b);
            int v=findId(z);
            if(!v){
                v=addState(z);
                if(v)bank[v].hits+=95;
                bank[j].hits+=80;revived++;
                break;
            }
            j=v;
        }
        if(!j||bank[j].best<0)continue;
        const auto &base=bank[j];
        unsigned options=legal(base.z);
        if(!options)continue;
        float noise[24];for(auto &x:noise)x=randf();
        int ids[6][25]={},used[6]={};
        float rate[6];float best=-1e5f;
        for(unsigned rem=options;rem;rem&=rem-1){
            int cmd=__builtin_ctz(rem);
            int u=j,reward=0;float prior=base.v;
            for(int step=0;step<24&&u;step++){
                int act=step?bank[u].best:cmd;
                if(act<0)break;
                State z=bank[u].z;
                int b=sample_rule(z,g,noise[step]);
                reward+=dyn(z,act,b);
                int v=findId(z);
                if(!v&&int(bank.size())<limit)v=addState(z);
                if(v)ids[cmd][used[cmd]++]=v;
                bool outside=!v||bank[v].best<0;
                prior=reward-(step+1)*rewardRate+(outside?evaluate(z)-.16f:bank[v].v);
                u=v;
                if(outside)break;
            }
            rate[cmd]=prior;best=max(best,prior);
        }
        for(unsigned rem=options;rem;rem&=rem-1){
            int cmd=__builtin_ctz(rem);
            float deficit=best-rate[cmd];
            for(int k=0;k<used[cmd];k++){
                auto &child=bank[ids[cmd][k]];
                child.hits+=deficit<.084f?8:(deficit<.225f?3:0);
                if(child.best<0){
                    child.hits+=deficit<.31f?48:4;marked++;
                }
            }
        }
    }
    cout<<"refresh "<<pass<<" leaks "<<revived<<" new "<<marked<<" vertices "<<bank.size()<<" time "<<elapsed()<<endl;
}
void sampleOccupancy(int count,int limit,bool report){
    int pass=0,score=0,leaks=0,frames=0;
    for(int e=0;e<count;e++){
        int g=modeRule<3?modeRule:modeRule==4?(e%2==0?0:2):e%3;
        bool early=e%4!=2;
        int u=sampleStart(early);
        if(e%5!=1&&!handoffState.empty())u=handoffState[gen()%handoffState.size()].first;
        int good=0;
        for(int t=0;t<400;t++){
            Vertex& n=bank[u];
            if(!u||n.best<0){leaks++;break;}
            int a=n.best;
            n.hits++;
            if(!early&&randf()<.018f)a=gen()%5;
            if(t<40&&e%13==0&&randf()<.03f)a=gen()%5;
            State z=n.z;
            int b=sample_rule(z,g,randf());
            int r=dyn(z,a,b);
            u=int(bank.size())<limit?addState(z):findId(z);
            if(u&&bank[u].best<0)bank[u].hits+=8;
            good+=r;frames++;score+=r;
            if(t==399)pass++;
        }
    }
    if(report)cout<<" trained "<<bank.size()<<" completed "<<pass<<" misses "<<leaks<<" est "<<(400.f*score/max(1,frames))<<" seconds "<<elapsed()<<endl;
}
// Keep the last K time-dependent actions. Low-density states use the discounted policy.
struct Tick{uint32_t n,slot;};
void deadline(string prefix,int H,int trials){
    int N=bank.size();
    vector<int> where(N);
    int used=1;
    for(int j=1;j<N;j++)where[j]=used++;
    int stride=(used+1)/2;vector<unsigned char> acts(size_t(stride)*(H+1),255);
    cout<<" timed states "<<used<<" total "<<N<<" duration "<<H<<endl;
    {
        Graph g(true);
        for(int h=1;h<=H;h++){
            for(int j=1;j<N;j++){
                auto &u=bank[j];
                float best=-1e6f;
                int a=u.best;
                int k=g.head[j].lo;
                for(unsigned rem=g.head[j].mask;rem;rem&=rem-1,k++){
                    int m=__builtin_ctz(rem);
                    auto &e=g.edges[k];
                    float x=e.r+g.value(e,u.p);
                    if(g.drop[k]>0)x+=g.drop[k]*max(0.f,rewardRate*(h-1.f)+clamp(u.v,-1.5f,1.5f)-cutoffLoss-e.r);
                    // Tie break only within rounding error.
                    if(x>best+1.e-6f||(m==u.best&&x>best-1.e-6f))best=x,a=m;
                }
                if(a<0||best<-.5f)best=max(0.f,rewardRate*h+clamp(u.v,-1.5f,1.5f)-.85f);
                g.w[j]=best;
                auto& q=acts[size_t(h)*stride+(j>>1)];if(j&1)q=(q&15)|((a&15)<<4);else q=a&15;
            }
            g.v.swap(g.w);
            if(h%80==0||h==H){
                double avg=0;for(int j:start)avg+=g.v[j];
                cout<<" h "<<h<<" start "<<avg/start.size()<<" seconds "<<elapsed()<<endl;
            }
        }
    }
    unordered_map<U,pair<int,int>> exceptions;
    vector<int> vis(N);
    // Compile nonstationary decisions visited on rollouts.
    int cnt[3]={},ex[3]={},scores[3]={},sumsteps[3]={};int sum=0;
    for(int e=0;e<trials;e++){
        int group=(e<min(6000,trials/2))||modeRule>=3||e%3==0?e%3:modeRule;
        bool reports=e<min(6000,trials/2);
        int h=reports?400:((e%11==0||e%5==1)?50+int(gen()%351):400-int(gen()%10));
        int i=sampleStart(reports||e%5!=1);
        if(!reports&&e%5!=1&&!handoffState.empty()){
            auto state=handoffState[gen()%handoffState.size()];
            i=state.first;h=400-state.second;
        }
        int r=0,steps=0;
        for(;h>0;h--){
            if(!i||bank[i].best<0)break;
            Vertex &u=bank[i];
            int a=u.best;
            vis[i]++;sum++;
            if(h<=H&&where[i]){
                int ac=(acts[size_t(h)*stride+(i>>1)]>>(4*(i&1)))&15;
                if(ac<6&&ac!=u.best){
                    a=ac;
                    U mark=futureKey(u.z,h);
                    auto &x=exceptions[mark];x.first=a;x.second++;
                }
            }
            State z=u.z;
            if(!reports&&e%17==0&&randf()<.028f)a=gen()%5;
            r+=dyn(z,a,sample_rule(z,group,randf()));steps++;
            i=findId(z);
        }
        if(reports){cnt[group]++;ex[group]+=(h>0);scores[group]+=r;sumsteps[group]+=steps;}
    }
    vector<Export> out;
    for(int j=1;j<N;j++){
        auto &v=bank[j];
        if(v.best>=0&&(vis[j]||v.count||v.hits))
            out.push_back({key(v.z),v.best,vis[j]+v.count+v.hits});
    }
    cout<<" coverage "<<out.size()<<" late "<<exceptions.size()<<" rollouts "<<sum<<endl;
    for(auto &e:exceptions)out.push_back({e.first,e.second.first,e.second.second});
    sort(out.begin(),out.end(),[](auto&a,auto&b){return a.code<b.code;});
    ofstream f(prefix+".raw",ios::binary);
    f.write((const char*)out.data(),sizeof(Export)*out.size());
    for(int k=0;k<3;k++)cout<<" model "<<k<<" finished "<<cnt[k]-ex[k]<<"/"<<cnt[k]<<" rate "<<(400.*scores[k]/max(1,sumsteps[k]))<<" lower "<<float(scores[k])/cnt[k]<<endl;
    cout<<" export "<<out.size()<<" seconds "<<elapsed()<<endl;
}
int main(int argc,char **argv){
    ios::sync_with_stdio(false);
    string name=argv[1];
    budget=atoi(argv[2]);modeRule=atoi(argv[3]);maxItems=atoi(argv[4]);extendFlags=atoi(argv[5]);
    discount=atof(argv[6]);discountMiss=atof(argv[7]);rewardRate=atof(argv[8])/400.f;
    int beams=atoi(argv[9]),width=atoi(argv[10]),H=atoi(argv[11]),depth=atoi(argv[12]),phases=atoi(argv[13]);
    ownRole=atoi(argv[14]);int trials=atoi(argv[15]);
    gen.seed(81054+modeRule*75+width);
    setup();initGreedy();
    sideFilter=atoi(argv[16]);variant26=atoi(argv[17]);
    cutoffLoss=atof(argv[18]);bias1=atof(argv[19]);tweak=atoi(argv[20]);
    for(int c:floor_){
        int front=-1;
        for(int j=4*c;j<4*c+4;j++){
            if(board[mate[j]]==1){
                if(front<0)front=j;
                canonical[j]=front;
            }else canonical[j]=j;
        }
    }
    assert(budget>5000&&maxItems<=3);
    unsigned n=1;while(n<unsigned(budget*1.6))n<<=1;
    slot.resize(n);mask=n-1;
    bank.reserve(budget+10);bank.emplace_back();
    int x,y;
    while(cin>>x>>y){
        if(sideFilter && (x/4%W<W/2)!=(sideFilter==1))continue;
        State z{0,{uint16_t(x),uint16_t(y)},{1,1},{23,23}};
        int i=addState(z);start.push_back(i);bank[i].count+=2;
    }
    assert(start.size());
    ifstream raw(name+".init",ios::binary);
    Input d;
    while(raw.read((char*)&d,sizeof d)){
        auto z=decodeState(d.id);
        if(z.items>=16777216u)continue;
        if(sideFilter && (z.s[0]/4%W<W/2)!=(sideFilter==1))continue;
        int j=addState(z);if(!j)break;
        if(d.step<0){
            bank[j].best=d.role;
            bank[j].hits+=max(1,min(11000,(-d.step)));
            bank[j].count+=3;
            continue;
        }
        if(d.role==ownRole && (d.step==6 || d.step==10 || d.step==14 || d.step==19 || d.step==26)){
            handoffState.emplace_back(j,d.step);
            bank[j].count+=65;
            bank[j].hits+=d.step==10||d.step==14?620:147;
        }
        if(d.role>=10){bank[j].best=(d.role-10)%10;bank[j].hits+=int(d.role/10)*58;bank[j].count+=100;}else bank[j].count+=d.step<16?8:2;
        if(d.step%8==0 || d.step==6 || d.step==10 || d.step==11)origin.push_back(j);
    }
    cout<<" init "<<start.size()<<" rows "<<origin.size()<<" states "<<bank.size()<<endl;
    int initial=0;
    for(int l=0;l<beams;l++){
        int r=l%3;
        if(modeRule<3)r=modeRule;
        if(modeRule==4)r=l%2==0?0:2;
        if(l%3==1){fillGain=.20f;plateGain=.114f;distGain=.019f;stockGain=.135f;}
        if(l%3==2){fillGain=.235f;plateGain=.084f;distGain=.017f;stockGain=.048f;}
        int nsc=start[(l*38+37)%start.size()];
        if((l%5>=3)&&!origin.empty())nsc=origin[gen()%origin.size()];
        scaffold(nsc,width,r,12);
    }
    fillGain=.19f;plateGain=.12f;distGain=.017f;stockGain=.09f;
    int base=bank.size();
    for(int pass=1;pass<=phases;pass++){
        int target=base+(budget-base)*pass/phases;
        if(pass>1)refresh(12800,base+(budget-base)*(pass-1)/phases+budget/(3*phases),pass);
        expand(target,pass-1);
        {
            Graph g(false);
            g.approximate(pass==phases?depth:pass==1?min(depth,124):min(depth,109));
        }
        sampleOccupancy(pass==phases?15000:11200,min(budget,target+budget/40),true);
    }
    deadline(name,H,trials);
}



