// Identify high-throughput paths by beam search, enlarge the basin of
// attraction around them and solve a stochastic shortest-path problem on it.
#include "peer22.h"
#include "dense19.h"
#include "motion20.h"
struct Datum{U key;uint8_t us,peer;uint16_t t;uint32_t r;};
struct Node21 {
    State z;float prior;float prob[6]={};float value=0;
    int act=-1,count=0,live=0;
};
struct Record21{U key;uint32_t move,count;};
int playRole;int mode21,capacity,reduce21[MAXS],maxItems,forced;
float gamma21,cost21,bonus21;
vector<Node21> net;
unordered_map<U,int> inv;
inline U keyOf(State z){
    z.s[0]=reduce21[z.s[0]];
    if(mode21==1)z.s[1]=reduce21[z.s[1]];
    return code(z);
}
inline State unpack21(U v){
    State z{};
    z.items=(v>>34)&0xffffff;
    z.s[0]=(v>>25)&511;z.s[1]=(v>>16)&511;
    z.h[0]=((v>>13)&7)*2+1;z.h[1]=((v>>10)&7)*2+1;
    z.p[0]=(v>>5)&31;z.p[1]=v&31;return z;
}
inline int lookup21(const State &z){
    auto it=inv.find(keyOf(z));return it==inv.end()?-1:it->second;
}
void expectation(Node21&v){
    auto& z=v.z;float*p=v.prob;
    if(mode21==0){
        for(style=0;style<3;style++){
            if(forced>=0&&forced!=style)continue;
            float u=forced>=0?1.f:(style==0?.42f:.29f);
            int a=intent(z);
            float s=style==0?.05f:style==1?.035f:.025f;
            if(a<0)s+=(1-s)*(a==-1?.15f:style==2?.1f:.25f);
            p[a<0?4:a]+=u*(1-s);
            for(int i=0;i<5;i++)p[i]+=.2f*s*u;
        }
    }else if(mode21==1){
        for(int j=0;j<peers;j++){
            ownRole=playRole;
            bank[j].sample(z,140,bank[j].tmp,0,p);
        }
        for(int j=0;j<6;j++)p[j]=.946f*p[j]/peers+(j<5?.0108f:0);
    }else if(mode21==3){
        for(int j=0;j<6;j++)actors[j].sample(z,j%2,p);
        for(int j=0;j<6;j++)p[j]/=6;
    }else{
        for(int j=0;j<countpg;j++)pgset[j].sample(z,130,.97f,p);
        for(int j=0;j<6;j++)p[j]=.993f*p[j]/countpg+(j<5?.0014f:0);
    }
    ownRole=playRole;
}
inline int include21(State z){
    if(z.items>=0x1000000u)return -1;
    U key=keyOf(z);
    auto iter=inv.find(key);
    if(iter!=inv.end())return iter->second;
    int j=net.size();if(j>=capacity)return -1;
    inv.emplace(key,j);
    Node21 u{z,evaluate(z)};
    expectation(u);u.value=u.prior;
    net.push_back(u);return j;
}
inline int legal21(const State &z,int*a){
    int h=z.h[0],s=z.s[0],f=mate[s],n=0;
    bool need=z.p[0]>20||z.p[1]>20,busy=z.p[0]<=20||z.p[1]<=20;
    auto touch=[&](int t,bool turn){
        if(board[t]==2){
            if(h==1)return get(z.items,t)!=1;
            if(get(z.items,t)!=1 || (z.items>>(8*maxItems)))return false;
            if(feeder[s])return useful[t];if(h==3)return useful[t]||!need;
            return h==5&&(!busy||z.h[1]==5);
        }
        return valid(z,0,t,turn);
    };
    if(touch(f,false)){a[n++]=5;if(h==9)return n;}
    for(int b=0;b<4;b++){
        int r=nxt[s][b];
        if(r/4!=s/4||(r!=s&&touch(mate[r],true)))a[n++]=b;
    }
    a[n++]=4;
    return n;
}
// Beam nodes survive by actual reward and a bounded estimate of unfinished
// tasks. The beam has no penalty for trajectories missing from demonstrations.
struct B21{int id,score,from,a;float quality,likelihood;};
void search21(int start,int width,int horizon){
    vector<B21>beam={{start,0,-1,0,0.f,0.f}},buf;
    vector<vector<B21>> trace;
    vector<int> seen(capacity,-1);
    for(int t=0;t<horizon&&net.size()<capacity*.37;t++){
        buf.clear();
        for(int p=0;p<int(beam.size());p++){
            auto&prev=beam[p];auto&v=net[prev.id];int commands[6],n=legal21(v.z,commands);
            int b=max_element(v.prob,v.prob+6)-v.prob;
            for(int j=0;j<n;j++){
                int a=commands[j];State z=v.z;
                int d=dyn(z,a,b);int id=include21(z);
                if(id<0||id==prev.id)continue;
                int cnt=prev.score+d;
                float l=prev.likelihood*.95f+1-v.prob[b];
                float rank=cnt+net[id].prior+.003f*randf()-.008f*l;
                if(seen[id]<0){
                    seen[id]=buf.size();buf.push_back({id,cnt,p,a,rank,l});
                }else if(buf[seen[id]].quality<rank)buf[seen[id]]={id,cnt,p,a,rank,l};
            }
        }
        if(buf.empty())break;
        for(auto&v:buf)seen[v.id]=-1;
        if(int(buf.size())>width){
            nth_element(buf.begin(),buf.begin()+width,buf.end(),[](auto&a,auto&b){return a.quality>b.quality;});
            buf.resize(width);
        }
        trace.push_back(buf);beam.swap(buf);
    }
    int best=max_element(beam.begin(),beam.end(),[](auto&a,auto&b){return a.quality<b.quality;})-beam.begin();
    cout<<"path "<<start<<" "<<trace.size()<<" "<<beam[best].score<<" "<<net.size()<<endl;
    for(int j=int(trace.size())-1;j>=0;j--){
        auto child=trace[j][best];
        best=child.from;auto&parent=net[j?trace[j-1][best].id:start];
        parent.act=child.a;parent.live+=20;
    }
}
struct Part21{int id;float mass;};
struct Arc21{int begin,end,action;float r;};
void solve21(int iterations){
    int N=net.size();vector<int> heads(N+1);
    vector<Arc21> arcs;vector<Part21> links;
    vector<float> v(N),w(N);
    arcs.reserve(4*N);links.reserve(12*N);
    for(int j=0;j<N;j++){
        Node21&u=net[j];v[j]=u.value;
        int a[6],n=legal21(u.z,a);heads[j]=arcs.size();
        for(int l=0;l<n;l++){
            int c=a[l];Arc21 e{int(links.size()),0,c,0};
            float mass=0.f;
            for(int b=0;b<6;b++)if(u.prob[b]>1.e-5){
                float p=u.prob[b];State z=u.z;
                int d=dyn(z,c,b);
                e.r+=p*d;
                int i=lookup21(z);
                if(i>=0){
                    mass+=p;
                    if(links.size()>e.begin&&links.back().id==i)links.back().mass+=gamma21*p;
                    else links.push_back({i,gamma21*p});
                }else e.r+=gamma21*p*(evaluate(z)-bonus21);
            }
            if(mass<.38f){links.resize(e.begin);continue;}
            e.end=links.size();arcs.push_back(e);
        }
    }
    heads[N]=arcs.size();
    for(int t=0;t<iterations;t++){
        for(int u=0;u<N;u++){
            int best=-1;
            float val=-1e5f;
            for(int a=heads[u];a<heads[u+1];a++){
                auto&e=arcs[a];float q=e.r;
                for(int j=e.begin;j<e.end;j++)q+=links[j].mass*v[links[j].id];
                if(q>val)best=e.action,val=q;
            }
            w[u]=best<0?net[u].prior-bonus21:val-cost21;
            if(t==iterations-1){net[u].act=best;net[u].value=w[u];}
        }
        w.swap(v);
    }
}
void widen21(int end){
    priority_queue<pair<float,int>> q;vector<char>done(capacity);
    for(int i=0;i<int(net.size());i++){
        Node21&v=net[i];
        if(v.live||v.count)q.emplace(logf(1+v.live+.6f*v.count)+.2f*randf(),i);
    }
    while(!q.empty()&&int(net.size())<end){
        auto[rank,j]=q.top();q.pop();if(done[j])continue;
        done[j]=1;Node21&u=net[j];
        int cmds[6],n=legal21(u.z,cmds);
        for(int l=0;l<n;l++)for(int b=0;b<6;b++){
            int a=cmds[l];float p=u.prob[b];
            bool follow=a==u.act;
            if(p<(follow?.0035f:.091f))continue;
            State z=u.z;int r=dyn(z,a,b);int i=include21(z);if(i<0||done[i])continue;
            float scale=follow?.35f:.95f;
            float pri=rank-scale+.31f*logf(p)+.8f*(net[i].prior+r-u.prior);
            q.emplace(pri,i);
        }
    }
}
int main(int argc,char**argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    playRole=ownRole=atoi(argv[10]);string name=argv[1];mode21=atoi(argv[2]);capacity=atoi(argv[3]);forced=atoi(argv[4]);maxItems=atoi(argv[5]);
    float expected=atof(argv[6]);gamma21=atof(argv[7]);bonus21=atof(argv[8]);int width=atoi(argv[9]);
    int count;cin>>count;clearBoard();prepare();cin>>peers;for(int j=0;j<peers;j++)bank[j].load(cin);
    if(mode21==2)readpg(name+".pg");
    if(mode21==3){ifstream f(name+".nn",ios::binary);f.read((char*)actors,sizeof actors);assert(f.good());}
    gen.seed(51129+mode21);
    for(int c:floor_){
        int f=-1;
        for(int j=4*c;j<4*c+4;j++){
            if(board[mate[j]]==1){if(f<0)f=j;reduce21[j]=f;}
            else reduce21[j]=j;
        }
    }
    net.reserve(capacity+2);inv.reserve(capacity+2);
    vector<int> startids,anchors;
    for(auto[p,q]:starts)startids.push_back(include21(State{0,{uint16_t(p),uint16_t(q)},{1,1},{23,23}}));
    ifstream demo(name+".demo",ios::binary);
    Datum d;while(demo.read((char*)&d,sizeof d)){
        int j=include21(unpack21(d.key));
        if(j>=0){net[j].count++;if(d.t%24==0)anchors.push_back(j);}
    }
    for(int k=0;k<4;k++)search21(startids[(k*29+9)%startids.size()],width,400);
    int base=net.size();int passes=4;
    for(int pass=0;pass<passes;pass++){
        widen21(base+(capacity-base)*(pass+1)/passes);
        cost21=expected/400.f;
        solve21(pass==0?112:pass==passes-1?104:63);
        int count=0,score=0,miss=0;
        for(int j=0;j<1500;j++){
            int i=(j%5==0&&anchors.size())?anchors[gen()%anchors.size()]:startids[gen()%startids.size()];
            State z=net[i].z;
            for(int t=0;t<400;t++){
                if(i<0||net[i].act<0){miss++;break;}
                int a=net[i].act;auto&e=net[i];e.live++;
                int b=0;float r=randf();
                while(b<5&&r>e.prob[b]){r-=e.prob[b];b++;}
                score+=dyn(z,a,b);count++;i=include21(z);
                if(i>=0&&net[i].act<0)net[i].live+=5;
            }
        }
        cout<<"pass "<<pass<<" n "<<net.size()<<" miss "<<miss<<" rate "<<400.f*score/max(1,count)<<endl;
    }
    vector<Record21> result;
    for(auto&v:net)if(v.act>=0)result.push_back({keyOf(v.z),uint32_t(v.act),uint32_t(v.live+v.count)});
    sort(result.begin(),result.end(),[](auto&a,auto&b){return a.key<b.key;});
    ofstream f(name+".data",ios::binary);f.write((char*)result.data(),result.size()*sizeof(Record21));return 0;
}
