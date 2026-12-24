// Model-based improvement of a response to a population of cooks.
// Each learner sees only the visible physical state. The corpus is a set of starting points.
#include "peer19.h"
#include "dense19.h"
struct Sample{U key;uint8_t us,peer;uint16_t t;uint32_t r;};
struct Site{
    State z;float prior;float p[6]={0};
    int visits=0; int deployed=0;int move=-1; float margin=0;float val=0;float cover=0;
};
struct Edge {int k; float w;};
struct Action {int a,start,stop;float constant,mass;};
struct Decision19{U key;float advantage;float mass;int action,count;};
unordered_map<U,int> keys;
vector<Site> graph;
bool tidy=false,closed19=false;int kind,limit19,version;
float rate19,gamma19;
int canon[MAXS],forced=-1;
int norm(int s){return canon[s];}
State restore(U v){
    State z{};
    z.items=(v>>34)&0xffffff;
    z.s[0]=(v>>25)&511;z.s[1]=(v>>16)&511;
    z.h[0]=((v>>13)&7)*2+1;z.h[1]=((v>>10)&7)*2+1;
    z.p[0]=(v>>5)&31;z.p[1]=v&31;
    return z;
}
inline U indexOf(State z){
    z.s[0]=norm(z.s[0]);
    if(kind==0||kind==1)z.s[1]=norm(z.s[1]);
    return code(z);
}
void model(Site &e){
    State z=e.z;
    float* p=e.p;
    if(kind==0){
        for(style=0;style<3;style++){
            if(forced>=0&&style!=forced)continue;
            float wt=forced>=0?1.f:(style==0?.40f:.30f);
            int a=intent(z);
            float s=style==0?.05f:style==1?.035f:.025f;
            if(a<0)s+=(1-s)*(a==-1?.15f:style==2?.10f:.25f);
            p[a<0?4:a]+=wt*(1-s);
            for(int j=0;j<5;j++)p[j]+=.2f*s*wt;
        }
    }else if(kind==1){
        for(int j=0;j<peers;j++){
            ownRole=j%2;
            bank[j].sample(z,130,bank[j].tmp,0,p);
        }
        for(int j=0;j<6;j++)p[j]=.974f*p[j]/peers+(j<5?.0052f:0);
    }else{
        for(int j=0;j<countpg;j++)pgset[j].sample(z,130,.98f,p);
        for(int j=0;j<6;j++)p[j]=.991f*p[j]/countpg+(j<5?.0018f:0);
    }
    ownRole=0;
}
inline int offer(State z,bool fresh){
    if(z.items>=0x1000000u)return -1;
    U key=indexOf(z);
    auto it=keys.find(key);if(it!=keys.end())return it->second;
    if(!fresh||int(graph.size())>=limit19)return -1;
    int n=graph.size();
    keys.emplace(key,n);
    Site e{z,evaluate(z)};
    e.val=e.prior;
    model(e);graph.push_back(e);
    return n;
}
inline int choices(const State&z,int *out){
    int a[6],n=avail(z,a),c=0;
    bool soup=0;
    if(z.h[0]==9&&board[mate[z.s[0]]]==7){out[0]=5;return 1;}
    for(int l=0;l<n;l++){
        int m=a[l],f=mate[z.s[0]];
        if(m==5&&board[f]==2&&z.h[0]!=1&&!relay&&(z.items>=256||(tidy && ((z.h[0]==3 && max(z.p[0],z.p[1])>20) || (z.h[0]==5 && min(z.p[0],z.p[1])<=20)))))continue;
        if(m<4&&norm(nxt[z.s[0]][m])==norm(z.s[0]))continue;
        out[c++]=m;
    }
    return c;
}
void widen(int budget){
    using P=pair<float,int>;
    priority_queue<P> heap;
    vector<char> done(graph.size()+budget+1,0);
    int end=min(limit19,int(graph.size())+budget);
    for(int i=0;i<(int)graph.size();i++){
       auto&e=graph[i];if(e.visits||e.deployed)
         heap.push({logf(1+e.visits+e.deployed*4.f)+.3f*randf(),i});
    }
    while(!heap.empty()&&int(graph.size())<end){
       auto [cost,i]=heap.top();heap.pop();
       if(done[i])continue;done[i]=1;
       Site t=graph[i];int a[6],n=choices(t.z,a);
       for(int b=0;b<6;b++)if(t.p[b]>(kind==0?.1f:.105f)){
          for(int j=0;j<n;j++){
             State x=t.z;int y=dyn(x,a[j],b);
             int id=offer(x,true);if(id<0||done[id])continue;
             float d=(a[j]==t.move?.2f:.96f)+.8f*(1-t.p[b])+.13f*(a[j]==4);
             if(x.items>t.z.items&&!relay)d+=.85f;
             heap.push({cost-d+(graph[id].prior+y-t.prior)*1.5f,id});
          }
       }
    }
}
void solve(int loops){
    int N=graph.size();vector<Action> acts;vector<Edge> edges;vector<int> ptr(N+1);
    acts.reserve(4*N);edges.reserve(10*N);
    vector<float> v(N),w(N);
    ownRole=0;
    float miss=closed19?(kind==0?1.3f:.36f):(kind==0?.25f:.145f);
    for(int i=0;i<N;i++){
        auto&e=graph[i];v[i]=e.val;
        int a[6],n=choices(e.z,a);
        ptr[i]=acts.size();
        for(int j=0;j<n;j++){
            int m=a[j];Action r{m,int(edges.size()),0,0,0};
            for(int b=0;b<6;b++)if(e.p[b]>.00001f){
                float p=e.p[b];State u=e.z;int d=dyn(u,m,b);
                r.constant+=p*d;if(tidy && u.items>e.z.items)r.constant-=.095f*p;
                int k=offer(u,false);
                if(k<0){r.constant+=gamma19*p*(evaluate(u)-miss);continue;}
                r.mass+=p;
                if(int(edges.size())>r.start&&edges.back().k==k)edges.back().w+=gamma19*p;
                else edges.push_back({k,gamma19*p});
            }
            if(r.mass<(kind==0?.48f:.30f)){edges.resize(r.start);continue;}
            r.stop=edges.size();
            acts.push_back(r);
        }
    }
    ptr[N]=acts.size();
    for(int t=0;t<loops;t++){
        for(int i=0;i<N;i++){
            float best=-1.e8f,second=-1.e8f;
            int choice=-1;
            for(int j=ptr[i];j<ptr[i+1];j++){
                auto&u=acts[j];float x=u.constant;
                for(int k=u.start;k<u.stop;k++)x+=v[edges[k].k]*edges[k].w;
                if(x>best){second=best;best=x;choice=j;}
                else if(x>second)second=x;
            }
            if(choice<0)w[i]=graph[i].prior-miss;
            else w[i]=best-rate19;
            if(t==loops-1){
                auto&e=graph[i];
                e.move=choice<0?-1:acts[choice].a;
                e.cover=choice<0?0.f:acts[choice].mass;
                e.margin=choice<0?0.f:min(best-second,.32f);
                e.val=w[i];
            }
        }
        v.swap(w);
    }
}
int main(int argc,char**argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    string out=argv[1];tidy=out.find("tidy")!=string::npos;closed19=out.find("safe")!=string::npos;int count;
    kind=atoi(argv[2]);limit19=atoi(argv[3]);rate19=atof(argv[4]);gamma19=atof(argv[5]);
    forced=atoi(argv[6]);gen.seed(224199+kind);
    cin>>count;assert(count==1);clearBoard();prepare();
    cin>>peers;for(int j=0;j<peers;j++)bank[j].load(cin);assert(cin.good());
    if(kind==2)readpg(out+".bin");
    for(int c:floor_){
        int t=-1;
        for(int k=0;k<4;k++){
            int u=c*4+k;
            if(board[mate[u]]==1){if(t==-1)t=u;canon[u]=t;}else canon[u]=u;
        }
    }
    graph.reserve(limit19+10);
    keys.reserve(limit19+10);
    vector<State> anchors;
    vector<int> primary;
    ifstream data(out+".demo",ios::binary);Sample buf;
    while(data.read((char*)&buf,sizeof buf)){
        State z=restore(buf.key);
        if(buf.t%16==0)anchors.push_back(z);
        int id=offer(z,true);
        if(id>=0){graph[id].visits++;if(buf.t==0)primary.push_back(id);}
    }
    assert(!primary.empty());cout<<"seeds "<<graph.size()<<endl;
    widen(int((limit19-graph.size())*.64));
    for(int pass=0;pass<3;pass++){
        solve(pass==0?125:pass==1?80:145);
        int hit=0,miss=0,score=0;
        vector<State> extra;
        int N=pass==2?3800:1600;
        for(int k=0;k<N;k++){
            State z=anchors[gen()%anchors.size()];
            if(k%3!=0)z=graph[primary[gen()%primary.size()]].z;
            for(int t=0;t<130;t++){
                int i=offer(z,false);
                if(i<0||graph[i].move<0){
                    if(i<0)extra.push_back(z);
                    miss++;break;
                }
                hit++;
                auto&e=graph[i];
                e.deployed++;
                float x=randf();int b=0;while(b<5&&x>e.p[b]){x-=e.p[b];++b;}
                score+=dyn(z,e.move,b);
            }
        }
        cout<<pass<<" "<<graph.size()<<" "<<hit<<" "<<miss<<" "<<400.f*score/hit<<endl;
        if(pass==2)break;
        for(auto&z:extra){int i=offer(z,true);if(i>=0)graph[i].deployed+=2;}
        widen(pass==0?(limit19-int(graph.size()))/2:limit19-int(graph.size()));
    }
    vector<Decision19> outbuf;
    for(auto&e:graph)if(e.move>=0&&(e.visits||e.deployed||e.margin>.013f||e.cover>.97f))
        outbuf.push_back({indexOf(e.z),e.margin,e.cover,e.move,e.visits+e.deployed});
    sort(outbuf.begin(),outbuf.end(),[](auto&a,auto&b){return a.key<b.key;});
    ofstream f(out+".data",ios::binary);f.write((char*)outbuf.data(),outbuf.size()*sizeof(Decision19));
    cout<<"records "<<outbuf.size()<<endl;
}



