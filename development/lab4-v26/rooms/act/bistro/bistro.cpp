// Public multiroom offline planner. One worker only. Branches are grouped by
// observed navigation, never by identity. All training rollouts randomize poses.
#include "flow.h"
#include <chrono>
using namespace flow;


#ifdef _WIN32
struct Commit26 {unsigned long length,load;unsigned long long total,free,commit,allowance,va,freeva,ext;};
extern "C" __declspec(dllimport) int __stdcall GlobalMemoryStatusEx(Commit26*);
extern "C" __declspec(dllimport) void __stdcall Sleep(unsigned long);
#endif
static void allowance26() {
#ifdef _WIN32
    Commit26 m{};m.length=sizeof m;
    while(GlobalMemoryStatusEx(&m) && m.allowance<(4200ULL<<20))Sleep(7000);
#endif
}
namespace cellar {
using Clock = std::chrono::steady_clock;
auto started=Clock::now();
double elapsed(){return std::chrono::duration<double>(Clock::now()-started).count();}
constexpr int SIZE=1<<23, MASK=(1<<24)-1;
struct Data {U key; uint32_t action,visits;};
struct NodeC {
    U key;
    float p[6],hint,value;
    int visits;
    uint16_t demo;
    int8_t play;
    uint8_t used;
};
struct ActorProb {uint8_t p[6][6];uint16_t weight[6];};
struct Edge {uint32_t k[6];float bias;};
struct Item{float score;int index;bool operator<(const Item&t)const{return score<t.score;}};
string dest;
int hashslot[SIZE],limit,selector[6],count_,altRoles,reweight;
float price,disc,debt,spread,tilt;
vector<NodeC> nodes;
vector<ActorProb> peers2;
vector<int> origin,anchor;
vector<Edge> edges;
vector<unsigned> heads;

int location(U key){
    int h=hash64(key)&(SIZE-1);
    while(hashslot[h]&&nodes[hashslot[h]].key!=key)h=(h+1)&(SIZE-1);
    return h;
}
// The in-memory model packs up to four shelf items. Reject an edge whose
// actions would write a fifth. Unsupported states use the fallback at runtime.
inline bool unsupported(const State&z,int a,int b){
    if(b!=5||z.h[1]==1)return false;
    int t=mate[z.s[1]];
    if(board[t]!=2||item(z.items,t)!=1)return false;
    if(family!=4&&z.h[1]==9)return true;
    if(z.items>=0x1000000u)return true;
    if(z.items>=0x10000u&&a==5&&z.h[0]!=1&&board[mate[z.s[0]]]==2)return true;
    return false;
}
inline int find(const State&z){return hashslot[location(encode(z))];}
void estimate(const State&z,NodeC&node){
    ActorProb h={};
    int r=ownRole;
    for(int l=0;l<count_;l++){
        if(altRoles)ownRole=l&1;
        float p[6]={};
        probabilities(z,selector[l],p);
        if(altRoles==2){
            ownRole=1-ownRole;
            float q[6]={};probabilities(z,selector[l],q);
            for(int b=0;b<6;b++)p[b]=(p[b]+q[b])*.5f;
        }
        float sum=accumulate(p,p+6,.0f);
        for(int b=0;b<6;b++){
            float q=max(0.f,(1.f-spread)*p[b]/sum+(b<5?.2f*spread:0));
            node.p[b]+=q/count_;
            h.p[l][b]=uint8_t(min(255,int(q*255.f+.5f)));
        }
    }
    ownRole=r;
    if(reweight>0)peers2.push_back(h);
}
int put(const State&state){
    U key=encode(state);
    int h=location(key);
    if(hashslot[h])return hashslot[h];
    int i=nodes.size();
    if(i>=limit)return 0;
    State z=decode(key);
    NodeC n={};n.key=key;n.play=-1;
    n.hint=n.value=potential(z);
    estimate(z,n);
    hashslot[h]=i;nodes.push_back(n);return i;
}
void prior(string file){
    int pos=file.find(':');
    int minimum=pos<0?1:atoi(file.substr(pos+1).c_str());
    file=file.substr(0,pos);
    ifstream f(file,ios::binary);assert(f.good());Data row;int count=0;
    while(f.read((char*)&row,sizeof row)){
        if(row.action>=6||row.visits<minimum)continue;
        State z=decode(row.key);int i=put(z);if(!i)continue;
        auto&n=nodes[i];count++;
        if(row.visits>=n.demo||n.play<0)n.play=row.action;
        n.demo=max<int>(n.demo,min(500u,row.visits));
        if((gen()&31)==0&&row.visits>=4)anchor.push_back(i);
    }
    cout<<" prior "<<file<<" loaded "<<count<<" graph "<<nodes.size()<<endl;
}
void starts_all(){
    for(int a:floor_)for(int b:floor_)if(a!=b){
        for(int j=0;j<4;j++)for(int k=0;k<4;k++){
            origin.push_back(put(State{0,{uint16_t(4*a+j),uint16_t(4*b+k)},{1,1},{23,23}}));
        }
    }
}
void expand(int cap,int pass){
    priority_queue<Item> heap;
    vector<float> rank(cap+1,-1e7);
    vector<uint8_t> closed(cap+1);
    auto offer=[&](int i,float w){
        if(i&&i<cap&&!closed[i]&&w>rank[i]){rank[i]=w;heap.push({w,i});}
    };
    for(int i=1;i<nodes.size();i++){
        auto&v=nodes[i];
        if(v.visits||v.demo){
            float scale=(pass==0?1.f:pass==1?.16f:.029f);
            offer(i,logf(.3f+v.visits+scale*v.demo)+.10f*randf());
        }
    }
    for(int i:origin)offer(i,pass==0?3.2f:1.65f);
    while(nodes.size()<cap&&!heap.empty()){
        auto top=heap.top();heap.pop();int i=top.index;
        if(closed[i])continue;closed[i]=1;
        auto&v=nodes[i];State z=decode(v.key);int moves[6],n=options(z,moves);
        for(int j=0;j<n;j++){
            int a=moves[j];bool guide=a==v.play;
            for(int b=0;b<6;b++){
                float p=v.p[b];if(p<(guide?.0011f:pass==0?.080f:pass==1?.035f:.014f))continue;
                if(unsupported(z,a,b))continue;
                State y=z;int sale=flow::advance(y,a,b);
                int k=put(y);if(!k)continue;
                float delta=sale+nodes[k].hint-v.hint;
                float r=top.score-(guide?.20f:.66f)+.46f*logf(p)+3.85f*delta;
                offer(k,r);
                if(nodes.size()>=cap)return;
            }
        }
    }
}
void compile(bool tail){
    int n=nodes.size();
    heads.assign(n+1,0);edges.clear();edges.reserve(size_t(n)*4.6);
    for(int i=1;i<n;i++){
        auto&v=nodes[i];State z=decode(v.key);
        int moves[6],na=options(z,moves);
        heads[i]=edges.size();
        for(int j=0;j<na;j++){
            Edge e={};int a=moves[j];float drop=0;
            for(int b=0;b<6;b++){
                float p=v.p[b];
                State y=z;int sale=flow::advance(y,a,b);
                int child=unsupported(z,a,b)?0:find(y);
                e.k[b]=child;e.bias+=p*sale;
                if(!child&&p>0.f){
                    drop+=p;
                    if(!tail)e.bias+=p*disc*(potential(y)-debt);
                }
            }
            if(drop>(tail?.57f:.72f)&&e.bias<.04f&&a!=v.play)continue;
            e.k[0]|=a<<24;
            edges.push_back(e);
        }
    }
    heads[n]=edges.size();
    size_t bytes=nodes.capacity()*sizeof(NodeC)+peers2.capacity()*sizeof(ActorProb)
        +sizeof(hashslot)+edges.capacity()*sizeof(Edge)+n*15;
    cout<<" time "<<elapsed()<<" nodes "<<n<<" edges "<<edges.size()<<" core "<<(bytes>>20)<<" MiB"<<endl;
}
inline float score(const float*p,const float*v,const Edge&e){
    const uint32_t*k=e.k;
    return ((p[0]*v[k[0]&MASK]+p[1]*v[k[1]])+(p[2]*v[k[2]]+p[3]*v[k[3]]))
        +(p[4]*v[k[4]]+p[5]*v[k[5]]);
}
void solve(int ticks){
    allowance26();compile(false);int n=nodes.size();
    vector<float> v(n),next(n);
    for(int i=1;i<n;i++)v[i]=nodes[i].value;
    float m=0;
    for(int t=1;t<=ticks;t++){
        if((t&15)==1)allowance26();
        for(int i=1;i<n;i++){
            const float*p=nodes[i].p;
            float best=-100.f;int play=-1;
            for(int j=heads[i];j<heads[i+1];j++){
                auto&e=edges[j];float q=e.bias+disc*score(p,v.data(),e);
                if(q>best)best=q,play=e.k[0]>>24;
            }
            next[i]=play>=0?best-price:nodes[i].hint-debt;
            if(t==ticks){nodes[i].value=next[i];nodes[i].play=play;}
        }
        next.swap(v);
        if(t%16==0){
            double sum=0;for(int i:origin)sum+=v[i];
            m=sum/origin.size();
            if(t+16<ticks)price=clamp(price+.0019f*(m+.16f),.005f,.036f);
        }
    }
    cout<<" solve "<<ticks<<" price/400 "<<400.f*price<<" origin "<<m<<" elapsed "<<elapsed()<<endl;
}
inline int draw(int i,int l){
    if(l<0||!reweight){
        float u=randf();int b=0;const float*p=nodes[i].p;
        while(b<5&&u>=p[b])u-=p[b++];return b;
    }
    const uint8_t*p=peers2[i].p[l];int total=accumulate(p,p+6,0);
    int u=gen()%total,b=0;while(b<5&&u>=p[b])u-=p[b++];return b;
}
void roll(int games,int phase,bool final){
    int n=nodes.size(),steps=0,sales=0,complete=0,full=0,stuck=0;
    int actorSteps[7]={},actorSales[7]={},actorFull[7]={},actorGames[7]={};
    for(int i=1;i<n;i++){
        nodes[i].visits/=5;
        if(reweight)for(auto&b:peers2[i].weight)b/=5;
    }
    for(int g=0;g<games;g++){
        int l=reweight&&g%5?gen()%count_:-1;
        int i=g%13==0&&!anchor.empty()?anchor[gen()%anchor.size()]:origin[gen()%origin.size()];
        State z=decode(nodes[i].key);int points=0;
        for(int t=0;t<400;t++){
            if(!i||nodes[i].play<0){
                if(i)nodes[i].visits+=28;
                break;
            }
            auto&v=nodes[i];int a=v.play;v.visits++;if(final)v.used=1;
            if(l>=0){auto&j=peers2[i].weight[l];if(j<65535)j++;}
            if(g%10==0&&randf()<.021f)a=gen()%5;
            int b=draw(i,l);
            if(unsupported(z,a,b))break;
            int r=flow::advance(z,a,b);
            steps++;sales+=r;points+=r;
            actorSteps[l+1]++;actorSales[l+1]+=r;
            if(t==399){
                complete++;full+=points;stuck+=!points;
                actorFull[l+1]+=points;actorGames[l+1]++;
            }
            i=final?find(z):put(z);
        }
    }
    cout<<" pass "<<phase<<" steps "<<steps<<" rate "<<400.f*sales/max(1,steps)
        <<" complete "<<complete<<"/"<<games<<" full "<<float(full)/max(1,complete)
        <<" zeros "<<stuck<<" time "<<elapsed()<<endl;
    if(reweight){
        cout<<" actors ";
        for(int l=0;l<=count_;l++)cout<<400.f*actorSales[l]/max(1,actorSteps[l])<<"/"<<float(actorFull[l])/max(1,actorGames[l])<<" ";
        cout<<endl;
    }
}
void posterior(float prior,float shrink){
    if(!reweight)return;
    int used=0;
    for(int i=1;i<nodes.size();i++){
        auto &h=peers2[i];auto&v=nodes[i];
        int total=accumulate(h.weight,h.weight+count_,0);if(!total)continue;
        float mix[6]={};
        for(int l=0;l<count_;l++){
            float w=(1.f-shrink)/count_+shrink*(h.weight[l]+prior/count_)/(total+prior);
            for(int b=0;b<6;b++)mix[b]+=w*h.p[l][b];
        }
        float mass=accumulate(mix,mix+6,.0f);used++;
        for(int b=0;b<6;b++)v.p[b]=mix[b]/mass;
    }
    cout<<" posterior "<<used<<endl;
}
void save(vector<Data>&rows,string suffix){
    sort(rows.begin(),rows.end(),[](const Data&a,const Data&b){return a.key<b.key;});
    ofstream out(dest+suffix,ios::binary);out.write((char*)rows.data(),sizeof(Data)*rows.size());
    cout<<" stored "<<dest<<suffix<<" "<<rows.size()<<" time "<<elapsed()<<endl;
}
void save_main(){
    vector<Data>rows;rows.reserve(nodes.size()/3);
    for(int i=1;i<nodes.size();i++){
        const auto&v=nodes[i];if(v.play<0)continue;
        if(!v.visits&&!v.demo&&!v.used&&v.key>>30)continue;
        rows.push_back({v.key,unsigned(v.play),unsigned(v.visits)});
    }
    save(rows,".data");
}
void terminal(int H){
    if(!H)return;
    allowance26();compile(true);int n=nodes.size();assert(size_t(n)*(H+1)<1800000000);
    vector<uint8_t> alt(size_t(n)*(H+1),7);
    vector<float> v(n),next(n);
    for(int t=1;t<=H;t++){
        if((t&15)==1)allowance26();
        for(int i=1;i<n;i++){
            const auto&w=nodes[i];int u=w.play;
            float best=0,old=0;
            for(int j=heads[i];j<heads[i+1];j++){
                const auto&e=edges[j];int a=e.k[0]>>24;
                float q=e.bias+score(w.p,v.data(),e);
                if(q>best)best=q,u=a;
                if(a==w.play)old=q;
            }
            next[i]=best;
            if(u!=w.play&&best>old+.001f&&w.key<(U(1)<<56))alt[t*n+i]=u;
        }
        next[0]=max(0.f,(t-26.f)*price-.52f);v.swap(next);
    }
    vector<Edge>().swap(edges);vector<unsigned>().swap(heads);
    vector<uint8_t> live(alt.size());
    int full=0,orders=0;
    for(int j=0;j<94000;j++){
        int l=reweight&&j%5?gen()%count_:-1;
        int i=origin[gen()%origin.size()];
        if(j>=20000&&j%4==0&&!anchor.empty())i=anchor[gen()%anchor.size()];
        State z=decode(nodes[i].key);int h=j<20000?400:H+gen()%126,pts=0;
        for(;h>0;h--){
            if(!i)break;
            auto&w=nodes[i];int a=w.play;
            if(h<=H&&alt[h*n+i]<6){
                int idx=h*n+i;a=alt[idx];
                if(live[idx]<255)live[idx]++;
            }
            if(a<0)break;
            if(j>=30000&&randf()<.017f)a=gen()%5;
            int b=draw(i,l);if(unsupported(z,a,b))break;
            pts+=flow::advance(z,a,b);i=find(z);
        }
        if(j<20000&&!h){full++;orders+=pts;}
    }
    vector<Data> rows;
    for(int t=1;t<=H;t++)for(int i=1;i<n;i++){
        int idx=t*n+i;
        if(live[idx])rows.push_back({nodes[i].key|(U(t)<<56),alt[idx],live[idx]});
    }
    cout<<" terminal "<<H<<" complete "<<full<<"/20000 mean "<<float(orders)/max(1,full)<<endl;
    save(rows,".end");
}
} // namespace cellar
int main(int argc,char**argv){
    using namespace cellar;
    ios::sync_with_stdio(false);cin.tie(nullptr);assert(argc>=14);
    string base=argv[1];dest=argv[2];
    int fam=atoi(argv[3]),mask=atoi(argv[4]),role=atoi(argv[5]);
    limit=atoi(argv[6]);reweight=atoi(argv[7]);
    int H=atoi(argv[8]);price=atof(argv[9])/400.f;disc=atof(argv[10]);
    debt=atof(argv[11]);spread=atof(argv[12]);int randomSeed=atoi(argv[13]);
    assert(limit<=5000000&&H<=126);
    init(base,fam,-mask,max(0,role));gen.seed(randomSeed);
    altRoles=max(0,-role);
    if(fam==4)altRoles=0;
    for(int i=0;i<(family==4?3:6);i++)if(mask&(1<<i))selector[count_++]=i;
    assert(count_);
    nodes.reserve(limit+1);nodes.emplace_back();
    if(reweight){peers2.reserve(limit+1);peers2.emplace_back();}
    starts_all();
    for(int j=14;j<argc;j++)prior(argv[j]);
    int ratio[4]={38,59,81,100};
    for(int pass=0;pass<4;pass++){
        allowance26();
        expand(max<int>(nodes.size(),limit*ratio[pass]/100),pass);
        solve(pass==3?164:96);
        roll(pass==3?25000:7700,pass,pass==3);
        if(pass<3)posterior(11,.81f);
    }
    if(reweight==2){
        posterior(8,.83f);solve(112);roll(19500,4,true);
    }
    save_main();terminal(H);
}
