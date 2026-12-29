// Public multiroom occupancy-conditioned planning. The partner is sampled
// once for a full rollout. Learn its local posterior from observed state visits.
#include "flow.h"
using namespace flow;
namespace learn {
constexpr int SIZE=1<<22;
struct Vertex{
    U key;
    float p[6],h,v;
    uint32_t visits;
    uint16_t demo;
    int8_t act;
    uint8_t flags;
};
struct Partner{
    uint8_t p[6][6];
    uint16_t seen[6];
};
struct Linkage{
    uint32_t next[6];
    float bias;
};
struct Sample{ U key; uint32_t action,count;};
struct Candidate{float score;int id;bool operator<(const Candidate &o)const{return score<o.score;}};
int hashindex[SIZE],capacity,masked,panel[6],nmember,mixtureRole,level;
vector<Vertex> graph;
vector<Partner> hidden;
vector<int> origins,anchors;
vector<uint32_t> heads;
vector<Linkage> edges;
float rho,discount,penalty,spread;
string dest;
int slot(U key){
    int idx=hash64(key)&(SIZE-1);
    while(hashindex[idx]&&graph[hashindex[idx]].key!=key)idx=(idx+1)&(SIZE-1);
    return idx;
}
int lookup(State z){return hashindex[slot(encode(z))];}
inline void forecast(const State&z,Vertex&v){
    Partner loc={};
    int role=ownRole;
    for(int j=0;j<nmember;j++){
        if(mixtureRole)ownRole=j%2;
        float p[6]={};
        probabilities(z,panel[j],p);
        if(mixtureRole==2){
            ownRole=1-ownRole;float alt[6]={}; probabilities(z,panel[j],alt);
            for(int b=0;b<6;b++)p[b]=.5f*(p[b]+alt[b]);
        }
        float sum=0;
        for(int b=0;b<6;b++)sum+=p[b];
        for(int b=0;b<6;b++){
            float q=(1-spread)*p[b]/sum+(b<5?.2f*spread:0);
            v.p[b]+=q/nmember;loc.p[j][b]=uint8_t(max(0,min(255,int(.5f+255.f*q))));
        }
    }
    ownRole=role;
    if(level>0)hidden.push_back(loc);
}
int include(State z){
    U key=encode(z);int h=slot(key);
    if(hashindex[h])return hashindex[h];
    int j=graph.size();if(j>=capacity)return 0;
    Vertex v={};v.key=key;v.act=-1;
    z=decode(key);v.v=v.h=potential(z);
    forecast(z,v);graph.push_back(v);hashindex[h]=j;
    return j;
}
void prior(const string&file){
    ifstream f(file,ios::binary); if(!f.good())return;
    Sample x;int n=0;
    while(f.read((char*)&x,sizeof x)){
        State z=decode(x.key);int i=include(z);
        if(!i||x.action>=6)continue;
        auto&v=graph[i];v.demo=max<int>(v.demo,min(300u,x.count));v.act=x.action;
        if((gen()&15)==0&&x.count>=5)anchors.push_back(i);
        n++;
    }
    cout<<" prior "<<file<<" "<<n<<" nodes "<<graph.size()<<endl;
}
void grow(int limit,int pass){
    priority_queue<Candidate> queue;
    vector<float> rank(limit+10,-9999.f);
    vector<uint8_t> closed(limit+10);
    auto put=[&](int i,float w){
        if(i>0&&i<limit&&!closed[i]&&w>rank[i]){rank[i]=w;queue.push({w,i});}
    };
    for(int i=1;i<graph.size();i++){
        Vertex &v=graph[i];
        if(v.visits||v.demo){
            float mass=.1f+v.visits+(pass==0?1.f:.09f)*v.demo;
            put(i,logf(mass)+.15f*randf());
        }
    }
    for(int j:origins)put(j,pass==0?3.7f:2.3f);
    while(!queue.empty()&&graph.size()<limit){
        Candidate c=queue.top();queue.pop();int i=c.id;
        if(closed[i])continue;closed[i]=1;
        Vertex&v=graph[i];State z=decode(v.key);int moves[6],na=options(z,moves);
        for(int j=0;j<na;j++){
            int a=moves[j];bool guide=a==v.act;
            for(int b=0;b<6;b++){
                float p=v.p[b];
                if(p<(guide?.0025f:pass==0?.075f:pass==1?.034f:.013f))continue;
                State y=z;int score=flow::advance(y,a,b);
                int k=include(y);if(!k)continue;
                float change=graph[k].h+score-v.h;
                float priority=c.score-(guide?.18f:.63f)+.48f*logf(p)+4.0f*change;
                put(k,priority);
                if(graph.size()>=limit)return;
            }
        }
    }
}
void clearEdges(){vector<Linkage>().swap(edges);vector<uint32_t>().swap(heads);}
constexpr int MASK=0xffffff;
void connect(bool terminal){
    int n=graph.size();
    heads.assign(n+1,0);edges.clear();edges.reserve(size_t(n)*5);
    for(int i=1;i<n;i++){
        Vertex &v=graph[i];State z=decode(v.key);
        int moves[6],na=options(z,moves);heads[i]=edges.size();
        for(int j=0;j<na;j++){
            int a=moves[j];Linkage e={};float uncovered=0;
            for(int b=0;b<6;b++){
                State y=z;int delivery=flow::advance(y,a,b);
                int t=e.next[b]=lookup(y);
                float p=v.p[b];
                e.bias+=p*delivery;
                if(!t){
                    uncovered+=p;
                    if(!terminal)e.bias+=discount*p*(potential(y)-penalty);
                }
            }
            if(uncovered>.75f&&e.bias<.10f&&a!=v.act)continue;
            e.next[0]|=a<<24;edges.push_back(e);
        }
    }
    heads[n]=edges.size();
    int mem=(graph.capacity()*sizeof(Vertex)+hidden.capacity()*sizeof(Partner)+sizeof(hashindex)+edges.capacity()*sizeof(Linkage)+n*14)>>20;
    cout<<" graph "<<n<<" edges "<<edges.size()<<" estimate "<<mem<<" MiB"<<endl;
}
inline float eval(const float*p,const vector<float>&v,const Linkage&e){
    auto y=e.next;
    return (p[0]*v[y[0]&MASK]+p[1]*v[y[1]])+(p[2]*v[y[2]]+p[3]*v[y[3]])+(p[4]*v[y[4]]+p[5]*v[y[5]]);
}
void solve(int iterations){
    connect(false);int n=graph.size();
    vector<float> v(n),next(n);for(int i=1;i<n;i++)v[i]=graph[i].v;
    for(int step=1;step<=iterations;step++){
        for(int i=1;i<n;i++){
            float best=-100.f;int action=-1;const float *p=graph[i].p;
            for(int j=heads[i];j<heads[i+1];j++){
                auto &e=edges[j];float value=e.bias+discount*eval(p,v,e);
                if(value>best)best=value,action=e.next[0]>>24;
            }
            next[i]=action<0?graph[i].h-penalty:best-rho;
            if(step==iterations)graph[i].v=next[i],graph[i].act=action;
        }
        next.swap(v);
        if(step%24==0){
            float avg=0;for(int i:origins)avg+=v[i];avg/=origins.size();
            // A start needs warm-up time before the first plate.
            rho=max(.009f,min(.039f,rho+.002f*(avg+.15f)));
        }
    }
    cout<<" predicted "<<rho*400.f<<endl;clearEdges();
}
inline int draw(int id,int latent){
    if(latent<0||!level){
        const auto &p=graph[id].p;float v=randf();int j=0;
        while(j<5&&v>p[j])v-=p[j++];return j;
    }
    const uint8_t *p=hidden[id].p[latent];
    int total=int(p[0])+int(p[1])+int(p[2])+int(p[3])+int(p[4])+int(p[5]);
    int v=gen()%total,j=0;while(j<5&&v>=p[j])v-=p[j++];return j;
}
void rollout(int count,int pass){
    for(int i=1;i<graph.size();i++){
        graph[i].visits/=6;
        if(level)for(auto &v:hidden[i].seen)v/=6;
    }
    int reward=0,nstep=0,full=0,all=0;
    for(int e=0;e<count;e++){
        int actor=(e%5&&level)?gen()%nmember:-1;
        int id=e%13==0&&!anchors.empty()?anchors[gen()%anchors.size()]:origins[gen()%origins.size()];
        State z=decode(graph[id].key);int points=0;
        for(int t=0;t<400;t++){
            if(!id||graph[id].act<0){if(id)graph[id].visits+=20;break;}
            Vertex&v=graph[id];int a=v.act;v.visits++;
            if(actor>=0){
                auto &b=hidden[id].seen[actor];if(b<65535)b++;
            }
            if(e%10==0&&randf()<.028f)a=gen()%5;
            int b=draw(id,actor);
            int r=flow::advance(z,a,b);
            points+=r;reward+=r;nstep++;
            if(t==399)full++,all+=points;
            id=pass<3?include(z):lookup(z);
        }
    }
    cout<<" pass "<<pass<<" steps "<<nstep<<" orders "<<reward<<" rate "<<400.f*reward/nstep<<" complete "<<full<<" mean "<<float(all)/max(full,1)<<endl;
}
void condition(float prior,float scale){
    if(!level)return;
    int live=0;
    for(int i=1;i<graph.size();i++){
        Vertex &v=graph[i];auto &h=hidden[i];
        int total=accumulate(h.seen,h.seen+nmember,0);
        if(total==0)continue;
        live++;
        float w[6]={};
        for(int j=0;j<nmember;j++){
            float coeff=(h.seen[j]+prior/nmember)/(total+prior);
            coeff=coeff*scale+(1-scale)/nmember;
            for(int b=0;b<6;b++)w[b]+=coeff*h.p[j][b];
        }
        float sum=accumulate(w,w+6,.0f);
        for(int b=0;b<6;b++)v.p[b]=w[b]/sum;
    }
    cout<<" occupancy update "<<live<<endl;
}
void store(){
    vector<Sample> out;out.reserve(graph.size());
    for(int i=1;i<graph.size();i++){
        auto &v=graph[i];if(v.act<0)continue;
        if(!v.visits&&!v.demo&&v.key>>30)continue;
        out.push_back({v.key,uint32_t(v.act),v.visits});
    }
    sort(out.begin(),out.end(),[](auto&a,auto&b){return a.key<b.key;});
    ofstream f(dest+".data",ios::binary);f.write((char*)out.data(),out.size()*sizeof(Sample));cout<<" stored "<<out.size()<<endl;
}
void terminal(int H){
    int n=graph.size();
    if(!H)return;
    assert(H<=128&&n<1550000);
    connect(true);vector<float> v(n),next(n);vector<uint8_t> alternatives(size_t(H+1)*n,7);
    for(int u=1;u<=H;u++){
        for(int i=1;i<n;i++){
            const Vertex&node=graph[i];auto p=node.p;
            float best=0,old=0;int a=node.act;
            for(int j=heads[i];j<heads[i+1];j++){
                const auto &e=edges[j];int m=e.next[0]>>24;
                float q=e.bias+eval(p,v,e);
                if(q>best)best=q,a=m;
                if(m==node.act)old=q;
            }
            next[i]=best;
            if(a!=node.act&&best>old+.002f&&node.key<(U(1)<<56))alternatives[u*n+i]=a;
        }
        next[0]=max(.0f,(u-24)*rho-.34f);next.swap(v);
    }
    clearEdges();int full=0,total=0;vector<uint8_t>used(size_t(H+1)*n,0);
    for(int e=0;e<50000;e++){
        int latent=e%4&&level?gen()%nmember:-1;
        int id=origins[gen()%origins.size()];
        if(e>=16000&&e%3==0&&!anchors.empty())id=anchors[gen()%anchors.size()];
        State z=decode(graph[id].key);int h=e<16000?400:H+16+gen()%109,score=0;
        for(;h>0;h--){
            if(!id)break;
            auto &v=graph[id];int a=v.act;
            if(h<=H&&alternatives[h*n+id]<6){
                int j=h*n+id;
                a=alternatives[j];if(used[j]<255)used[j]++;
            }
            if(a<0)break;
            if(e>25000&&randf()<.017f)a=gen()%5;
            int b=draw(id,latent);score+=flow::advance(z,a,b);id=lookup(z);
        }
        if(h==0&&e<16000)full++,total+=score;
    }
    vector<Sample>out;
    for(int u=1;u<=H;u++)for(int i=1;i<n;i++){
        int j=u*n+i;if(used[j])out.push_back({graph[i].key|(U(u)<<56),alternatives[j],used[j]});
    }
    sort(out.begin(),out.end(),[](auto&a,auto&b){return a.key<b.key;});
    ofstream f(dest+".end",ios::binary);f.write((char*)out.data(),out.size()*sizeof(Sample));
    cout<<" terminal "<<H<<" records "<<out.size()<<" complete "<<full<<" mean "<<float(total)/max(1,full)<<endl;
}
#include "conditional.h"
} // namespace
int main(int argc,char**argv){
    using namespace learn;
    ios::sync_with_stdio(false);cin.tie(nullptr);
    assert(argc>=14);
    string base=argv[1];dest=argv[2];int fam=atoi(argv[3]),which=atoi(argv[4]),role=atoi(argv[5]);
    capacity=atoi(argv[6]);level=atoi(argv[7]);int H=atoi(argv[8]);rho=atof(argv[9])/400.f;
    discount=atof(argv[10]);penalty=atof(argv[11]);spread=atof(argv[12]);int seed0=atoi(argv[13]);
    assert(capacity<1550000);
    init(base,fam,which,max(role,0));
    mixtureRole=role<0?-role:0;
    gen.seed(seed0);
    for(int j=0;j<(family==4?3:M);j++)if((which>=0&&j==which)||(which<0&&((-which)&(1<<j))))panel[nmember++]=j;
    assert(nmember);
    graph.reserve(capacity+1);graph.emplace_back();if(level)hidden.reserve(capacity+1),hidden.emplace_back();
    for(auto [a,b]:starts)origins.push_back(include(State{0,{uint16_t(a),uint16_t(b)},{1,1},{23,23}}));
    for(int j=14;j<argc;j++)prior(argv[j]);
    for(int phase=0;phase<4;phase++){
        int ratio[4]={38,60,80,100};grow(max(int(graph.size()),capacity*ratio[phase]/100),phase);
        solve(phase==3?132:72);
        rollout(phase==3?11000:4100,phase);
        if(phase!=3)condition(10.f,.86f);
    }
    if(level>=2){
        condition(16.f,.91f);solve(106);rollout(9000,4);
    }
    if(level>=3)persistent(level-2);
    store();terminal(H);
}
