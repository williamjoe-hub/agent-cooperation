// Offline model-based reinforcement learning against a cooperative, fallible navigator.
// A graph node contains both visible poses, held objects, pot clocks and counter stock.
#include "response8.h"
#include <chrono>
static int go8[MAXC][MAXS],target8=0;
static float pCost[2];
static int margin8[]={20,-1,3,9,20,0},progress8[]={0,1,4,7,1,8};
static double bias8[]={0,0,.6,1.6,.5,0};
int jointPrediction(const State& z){
    // A cook empty-handed takes the earliest plate job if closer. Otherwise fetch food.
    int s=z.s[1],m=z.s[0],h=z.h[1],g=z.h[0],profile=target8;
    bool need=false;int busy=0,eta=100,pt=0;
    for(int j=0;j<np;j++){
        if(z.p[j]>20) need=true;
        else{busy++;if(z.p[j]<eta)eta=z.p[j],pt=pots[j];}
    }
    int pd[2]={200,200},bc[2]={-1,-1};
    int has=(h==5)+(g==5);
    if(busy>has){
        auto plate=[&](int c){
            for(int l=0;l<2;l++)if(z.h[l]==1){
                int dt=reach[c][z.s[l]]+cost[c][pt];
                if(dt<pd[l]&&(eta==0||!need||(margin8[profile]>=0&&eta<=dt+margin8[profile])))pd[l]=dt,bc[l]=c;
            }
        };
        for(int c:plates)plate(c);
        for(auto t=z.items;t;t>>=8)if(t&128)plate(t&127);
    }
    int goal=-1; double best=999;
    auto offer=[&](int c,double v){if(v<best)best=v,goal=c;};
    auto drop=[&](){for(int c:counters)if(get(z.items,c)==1)offer(c,reach[c][s]);};
    if(h==9){for(int c:goals)offer(c,reach[c][s]);}
    if(h==5){
        for(int j=0;j<np;j++)if(z.p[j]<=20)offer(pots[j],max(z.p[j]+1,reach[pots[j]][s])+.1*z.p[j]);
        if(goal<0)drop();
    }else if(h==3){
        if(need){
            for(int j=0;j<np;j++)if(z.p[j]>20)offer(pots[j],reach[pots[j]][s]+progress8[profile]*(z.p[j]-21)+bias8[profile]*pCost[j]);
        }else if(!has&&pd[0]>=200&&g!=1)drop();
        else{
            for(int j=0;j<np;j++)offer(pots[j],z.p[j]+.5*reach[pots[j]][s]);
            if(goal>=0&&reach[goal][s]<=3)return 4;
        }
    }else if(h==1){
        if(pd[1]<200 && (pd[1]<pd[0] || (busy>1&&!has&&max(z.p[0],z.p[1])<=7)))goal=bc[1];
        else if(need||has||pd[0]<200||pd[1]<200){
            auto food=[&](int c){
                int d=INF;
                for(int j=0;j<np;j++)if(!need||z.p[j]>20)d=min(d,cost[c][pots[j]]);
                offer(c,reach[c][s]+.45*d);
            };
            for(int c:onions)food(c);
            for(auto t=z.items;t;t>>=8)if(!(t&128))food(t&127);
        }
    }
    int a=goal<0?4:go8[goal][s];
    if(a==5&&h==5&&board[goal]==8&&z.p[potAt(goal)]>0)return 4;
    return a;
}
struct Edge8{int to;short a,served;};
struct Rec8{uint64_t id;float v;uint8_t a,pad[3];};
struct Packed8{int n=0;Edge8 edge[6];};
int main(int argc,char**argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    setup();initGreedy();
    for(int j=0;j<np;j++){
        int d=INF;
        for(int o:onions)d=min(d,cost[o][pots[j]]);
        pCost[j]=d+.3f*minX[pots[j]];
    }
    for(int c=0;c<W*H;c++)if(!faces[c].empty())for(int x:floor_)for(int dir=0;dir<4;dir++)cin>>go8[c][4*x+dir];
    int n,width,depth8,iterations;
    cin>>target8>>n>>width>>depth8>>iterations;
    unordered_map<U,int> ids;
    vector<U> keys;
    vector<int> counts;
    auto insert=[&](const State& z){
        if(z.items>=0x1000000u)return;
        auto p=ids.emplace(code(z),int(keys.size()));
        if(p.second)keys.push_back(code(z)),counts.push_back(1);
        else counts[p.first->second]++;
    };
    vector<int> rewards;
    unordered_map<U,int> routes;
    int searches=0;
    for(int e=0;e<n;e++){
        int x,y,role,seq;
        cin>>x>>y>>role>>seq;gen.seed(seq);ownRole=role;
        State z{0,{(uint16_t)x,(uint16_t)y},{1,1},{23,23}};
        int orders=0;
        unordered_map<U,int> seen8;
        for(int t=0;t<400;t++){
            if(z.items>=0x1000000u)break;
            insert(z);
            auto key=code(z);
            int a;
            if(routes.count(key)&&seen8[key]<3&&randf()>.025f)a=routes[key];
            else{
                fillGain=.158f+.054f*randf();cookGain=.105f+.11f*randf();distGain=.009f+.008f*randf();stockGain=.04f+.07f*randf();plateGain=.118f+.075f*randf();
                auto path=plan(z,width,depth8);searches++;State q=z;
                for(int t=0;t<int(path.size());t++){
                    insert(q);if(t+22<int(path.size()))routes[code(q)]=path[t];
                    dyn(q,path[t],jointPrediction(q));
                }
                a=path.empty()?4:path[0];routes[key]=a;
            }
            int b=jointPrediction(z);
            if(randf()<(e%3==0?.16f:.064f))b=gen()%5;
            if(++seen8[key]>3||randf()<.011f)a=gen()%5;
            orders+=dyn(z,a,b);
        }
        rewards.push_back(orders);
    }
    int initialSize=int(keys.size());
    for(int s=0;s<initialSize;s++){
        State z=unpack(keys[s]);int as[6],n=avail(z,as),b=jointPrediction(z);
        for(int i=0;i<n;i++){
            State v=z;dyn(v,as[i],b);if(ids.count(code(v))||v.items>=0x1000000u)continue;
            int bs[6],m=avail(v,bs),bb=jointPrediction(v);
            for(int j=0;j<m;j++){
                State u=v;dyn(u,bs[j],bb);auto it=ids.find(code(u));
                if(it!=ids.end()&&it->second<initialSize){insert(v);break;}
            }
        }
    }
    int N=keys.size();
    vector<float> v(N),nv(N);
    vector<int> a(N);
    vector<Packed8> graph(N);
    for(int s=0;s<N;s++){
        State z=unpack(keys[s]);int as[6],n=avail(z,as),b=jointPrediction(z);
        for(int i=0;i<n;i++){
            State u=z;int r=dyn(u,as[i],b);
            auto it=ids.find(code(u));if(it==ids.end()||u.items>=0x1000000u)continue;
            auto &p=graph[s];
            p.edge[p.n++]={it->second,(short)as[i],(short)r};
        }
    }
    for(int t=0;t<iterations;t++){
        for(int s=0;s<N;s++){
            float best=0;int action=4;
            auto &p=graph[s];
            for(int j=0;j<p.n;j++){
                auto &edge=p.edge[j];float q=edge.served+.991f*v[edge.to];
                if(q>best)best=q,action=edge.a;
            }
            nv[s]=.24f*v[s]+.76f*best;a[s]=action;
        }
        v.swap(nv);
    }
    ofstream out(argv[1],ios::binary);
    int written=0;
    for(int i=0;i<N;i++)if(v[i]>.78f){
        Rec8 rec{keys[i],v[i],uint8_t(a[i]),{0}};
        out.write((char*)&rec,sizeof(rec));written++;
    }
    cout<<initialSize<<" "<<N<<" "<<written<<" "<<searches<<"\n";
    for(int v:rewards)cout<<v<<" ";
    cout<<"\n";
}
