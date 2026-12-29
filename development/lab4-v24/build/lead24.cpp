// Train best responses on a sparse occupancy-weighted game graph. Each state
// evaluates the same six possible teammate moves for every controlled move.
// Offline only. No partner model parameters are required by the final planner.
#include "lib/peer19.h"
#include "lib/dense19.h"
#include "lib/motion20.h"
#include <sstream>
#include <limits>
#include <iomanip>

struct Visit24{ U code; uint32_t wt,turn; };
struct Choice24{U code; uint32_t action, visits;};
struct RespNode{
    State z;
    float p[6];
    float value;
    uint32_t demo=0,vis=0;
    int best=-1;
};
struct Move24{uint32_t child[6]; float base,immediate,lost; int a;};
struct Arc24{float priority;uint32_t id;bool operator<(const Arc24&y)const{return priority<y.priority;}};
int group,capacity,shelves,phase,mode24;
float rate,discount,penalty,loose,risk24,passive24,drag24;
int horizon=0;
vector<unsigned char> tail24;
int reduce24[MAXS],goal24[MAXS];
vector<RespNode> net24;
vector<int> init24,states24;
vector<uint32_t> H24;
uint32_t mask24;
inline U askey(State z){
    if(!(mode24&4))z.s[0]=reduce24[z.s[0]];
    if(group==4||mode24&8)z.s[1]=reduce24[z.s[1]];
    return code(z);
}
State undo24(U c){
    State z{};z.items=c>>34;z.s[0]=(c>>25)&511;z.s[1]=(c>>16)&511;
    z.h[0]=((c>>13)&7)*2+1;z.h[1]=((c>>10)&7)*2+1;
    z.p[0]=(c>>5)&31;z.p[1]=c&31;
    return z;
}
inline uint32_t slot24(U key){
    uint32_t k=hash64(key)&mask24;
    while(H24[k] && askey(net24[H24[k]-1].z)!=key)k=(k+1)&mask24;
    return k;
}
inline int find24(State z){
    if(z.items>=0x1000000u)return -1;
    return int(H24[slot24(askey(z))])-1;
}
void expectation24(const State& z,float *p){
    for(int b=0;b<6;b++)p[b]=0;
    if(group<3||group==7||group==8){
        for(int k=0;k<3;k++){
            float u=group==7?1.f/3:group==8?(k==1?0.f:.5f):k==group?1.f:0.f;
            if(!u)continue;
            style=k;int a=intent(z);
            float s=k==0?.05f:k==1?.035f:.025f;
            if(a<0)s+=(1-s)*(a==-1?.15f:k==2?.1f:.25f);
            p[a<0?4:a]+=u*(1-s);
            for(int i=0;i<5;i++)p[i]+=.2f*s*u;
        }
    }else if(group<=4){
        float noise=0,T=0;
        for(int j=0;j<peers;j++){
            ownRole=j%2;float temp[6]={};
            bank[j].sample(z,95,bank[j].tmp,0,temp);
            float eps=bank[j].noise;
            for(int a=0;a<6;a++)p[a]+=(1-eps)*temp[a]+(a<5?.2f*eps:0);
        }
        for(int a=0;a<6;a++)p[a]/=peers;
    }else if(group==5){
        for(int j=0;j<6;j++)actors[j].sample(z,j%2,p);
        for(int a=0;a<6;a++)p[a]/=6;
    }else if(group==6){
        if(passive24<1.f){
            for(int j=0;j<countpg;j++)pgset[j].sample(z,124,1.0f,p);
            for(int a=0;a<6;a++)p[a]/=countpg;
        }
        // Model the uncertainty of frozen partners that persistently fail to
        // interact, instead of counting on another fresh sample next frame.
        int q=z.s[1],t=z.s[0];
        float share=passive24;
        if(mode24&64){
            bool danger=mate[q]==t/4;
            bool atPot=board[mate[q]]==8;
            if(atPot&&valid(z,1,mate[q]))share*=.78f;
            if(danger)share*=.72f;
        }
        for(int b=0;b<6;b++)p[b]*=(1.f-share);
        p[4]+=share*drag24;
        float orient=(mode24&8)?0.f:share*(1.f-drag24)*.38f;
        p[q%4]+=orient;
        for(int a=0;a<4;a++)p[a]+=(share*(1.f-drag24)-orient)*.25f;
        if(mode24&128){
            // Prefer interaction only after reaching the correct workstation.
            float x=p[5];
            if(board[mate[q]]<=2){p[5]*=.5f;p[4]+=x*.5f;}
        }
    }else abort();
    float sum=0;
    for(int a=0;a<6;a++){p[a]=max(0.f,p[a]*(1.f-loose)+(a<5?.2f*loose:0));sum+=p[a];}
    for(int a=0;a<6;a++)p[a]/=sum;
    ownRole=0;
}
inline int add24(State z){
    if(z.items>=0x1000000u)return -1;
    U key=askey(z);uint32_t k=slot24(key);
    if(H24[k])return int(H24[k])-1;
    int n=net24.size();if(n>=capacity)return -1;
    RespNode u{};u.z=z;u.value=evaluate(z);u.best=-1;
    expectation24(z,u.p);net24.push_back(u);H24[k]=n+1;return n;
}
inline int actions24(State z,int*a){
    int h=z.h[0],s=z.s[0],f=mate[s],n=0;
    bool need=false,busy=false;for(int i=0;i<np;i++){need|=z.p[i]>20;busy|=z.p[i]<=20;}
    auto touch=[&](int t,bool turn){
        if(board[t]==2){
            bool empty=get(z.items,t)==1;
            if(h==1)return !empty;
            if(!empty||(z.items>>(8*shelves)))return false;
            if(mode24&32)return false;
            if(h==3)return useful[t]||!need||reach[goals[0]][s]<5||(mode24&1);
            if(h==5)return !busy||z.h[1]==5||(mode24&2);
            return false;
        }
        return valid(z,0,t,turn);
    };
    if(touch(f,false)){
        a[n++]=5;if(h==9)return n;
    }
    for(int b=0;b<4;b++){
        int u=nxt[s][b];if(u/4!=s/4||(u!=s&&touch(mate[u],true)))a[n++]=b;
    }
    a[n++]=4;return n;
}
void expand24(int target){
    if((int)net24.size()>=target)return;
    vector<float> score(capacity,-1e7);
    vector<unsigned char> marked(capacity);
    priority_queue<Arc24> q;
    for(uint32_t i=0;i<net24.size();i++){
        auto &u=net24[i];
        if(!u.demo&&!u.vis)continue;
        float w=logf(.75f+u.vis*2+u.demo*(phase?.30f:1.f));
        score[i]=w;q.push({w,i});
    }
    while(!q.empty()&&(int)net24.size()<target){
        auto node=q.top();q.pop();auto j=node.id;
        if(marked[j])continue;
        marked[j]=1;
        auto&u=net24[j];
        int aa[6];int n=actions24(u.z,aa);
        float here=evaluate(u.z);
        for(int l=0;l<n;l++){
            int a=aa[l];bool follow=a==u.best;
            for(int b=0;b<6;b++){
                float p=u.p[b];if(p<(follow?.0020f:phase?.064f:.098f))continue;
                State v=u.z;int d=dyn(v,a,b);
                int k=add24(v);if(k<0||marked[k])continue;
                float x=node.priority+.6f*logf(max(p,.0001f))-(follow?.28f:.73f)+(evaluate(v)+d-here)*1.05f;
                if(x>score[k]){score[k]=x;q.push({x,(uint32_t)k});}
            }
        }
    }
}
struct Edges24{
    vector<int> start;
    vector<Move24> steps;
    vector<float> values,copy;
    Edges24(int count):start(count+1),values(count+1),copy(count+1){
        steps.reserve(count*5);
        for(int j=0;j<count;j++){
            auto &u=net24[j];values[j+1]=u.value;start[j]=steps.size();
            int aa[6],n=actions24(u.z,aa);
            for(int l=0;l<n;l++){
                int a=aa[l];Move24 e{};e.a=a;float lost=0;
                for(int b=0;b<6;b++){
                    float p=u.p[b];if(p<.000025f)continue;
                    State z=u.z;int r=dyn(z,a,b);int k=find24(z);
                    if(k!=-1)e.child[b]=k+1;
                    else{e.base+=discount*p*(evaluate(z)-penalty);lost+=p;}
                    e.base+=p*r;e.immediate+=p*r;
                }
                if(mode24&256){
                   if(e.a==4)e.base-=.004f;
                   if(e.a==5&&u.z.h[0]!=1&&board[mate[u.z.s[0]]]==2)e.base-=.053f;
                }
                e.lost=lost;if(lost<.91f)steps.push_back(e);
            }
        }
        start[count]=steps.size();
    }
    inline float qvalue(const Move24&e,const float*p,const float*v){
        const auto*i=e.child;
        float y=p[0]*v[i[0]]+p[1]*v[i[1]]+p[2]*v[i[2]]+p[3]*v[i[3]]+p[4]*v[i[4]]+p[5]*v[i[5]];
        // Distributionally conservative backup discourages long stalls due to a wrong guess.
        if(risk24>0){
            float mean=y/(1.00001f-e.lost);
            float d=0;
            for(int b=0;b<6;b++)if(i[b])d+=p[b]*max(0.f,mean-v[i[b]]);
            y-=risk24*d;
        }
        return e.base+discount*y;
    }
    void converge(int rounds){
        int N=net24.size();
        for(int k=0;k<rounds;k++){
            for(int j=0;j<N;j++){
                auto&n=net24[j];
                float mx=-999;int a=-1;
                for(int e=start[j];e<start[j+1];e++){
                    float y=qvalue(steps[e],n.p,values.data());
                    if(y>mx){mx=y;a=steps[e].a;}
                }
                copy[j+1]=a>=0?mx-rate:evaluate(n.z)-penalty;
                if(k==rounds-1){n.value=copy[j+1];n.best=a;}
            }
            if(k%8==7){
                float b=0;for(int i:init24)b+=copy[i+1];
                b=b/init24.size()+.048f;
                for(int j=1;j<=N;j++)copy[j]-=b;
            }
            copy.swap(values);
        }
    }
};
inline int pick24(float *p){
    float u=randf();int j=0;
    while(j<5&&u>p[j]){u-=p[j];j++;}
    return j;
}
void rollout24(int episodes,int lim,bool final){
    long long delivered=0,steps=0,exits=0,finish=0,complete=0;
    for(int e=0;e<episodes;e++){
        int id=init24[gen()%init24.size()];
        bool natural=e%3!=1||states24.empty();
        if(!natural)id=states24[gen()%states24.size()];
        int good=0;State z=net24[id].z;
        for(int t=0;t<400;t++){
            if(id<0||net24[id].best<0){
                if(natural)exits++;
                if(id>=0)net24[id].vis+=4;
                break;
            }
            RespNode&u=net24[id];int a=u.best;
            u.vis+=1;
            if(e%15==2&&randf()<.035f)a=gen()%5;
            int b=pick24(u.p);
            if((mode24&16)&&e%4<2){
                if(group==6)b=pgset[e/4%countpg].sample(z,t,.95f);
                if(group==3||group==4){
                    auto&peer=bank[e/4%peers];ownRole=e&1;b=peer.sample(z,t,peer.tmp,peer.noise);ownRole=0;
                }
                if(group==5){float tmp[6]={};actors[e/4%6].sample(z,e&1,tmp);b=pick24(tmp);}
            }
            int r=dyn(z,a,b);
            if(natural){delivered+=r;steps++;good+=r;}
            id=(int(net24.size())>=lim||final)?find24(z):add24(z);
            if(t==399&&natural){complete++;finish+=good;}
        }
    }
    cout<<" graph "<<net24.size()<<" roll "<<(400.*delivered/max(1ll,steps))<<" steps "<<steps<<" deliveries "<<delivered<<" misses "<<exits<<" complete "<<complete<<" mean "<<(1.*finish/max(1ll,complete))<<endl;
}
#include "deadline24.h"
void export24(const string&path){
    vector<Choice24> out;
    for(auto&u:net24){
        if(u.best<0)continue;
        uint32_t w=u.vis+u.demo*2;
        if(!w&&u.z.items!=0)continue;
        out.push_back({askey(u.z),unsigned(u.best),w});
    }
    exception24(out,tail24,horizon);
    sort(out.begin(),out.end(),[](const auto&a,const auto&b){return a.code<b.code;});
    ofstream f(path+".bin",ios::binary);
    f.write((char*)out.data(),out.size()*sizeof(Choice24));
    cout<<"exported "<<out.size()<<endl;
}
int main(int argc,char**argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    string prefix=argv[1];
    group=atoi(argv[2]);capacity=atoi(argv[3]);shelves=atoi(argv[4]);rate=atof(argv[5])/400.;discount=atof(argv[6]);
    penalty=atof(argv[7]);mode24=atoi(argv[8]);loose=atof(argv[9]);int stages=atoi(argv[10]);passive24=atof(argv[13]);drag24=atof(argv[14]);horizon=atoi(argv[11]);risk24=atof(argv[12]);assert(horizon<64);
    int cnt;cin>>cnt;clearBoard();prepare();
    if(group==3||group==4){
        cells24=group==3;cin>>peers;for(int j=0;j<peers;j++)bank[j].load(cin);
    }
    if(group==5){ifstream f(prefix+".nn",ios::binary);f.read((char*)actors,sizeof actors);assert(f.good());}
    if(group==6)readpg(prefix+".pg");
    assert(cnt==1 && starts.size()==320 && cin.good() && np>=1 && np<=2);gen.seed(24196+group);
    for(int c:floor_){
       int r=-1;
       for(int s=4*c;s<4*c+4;s++){
         if(board[mate[s]]==1){if(r<0)r=s;reduce24[s]=r;}
         else reduce24[s]=s;
       }
    }
    size_t slots=1;while(slots*7<10*capacity)slots*=2;
    H24.resize(slots);mask24=slots-1;
    net24.reserve(capacity+8);
    for(auto [a,b]:starts){
        int j=add24(State{0,{(uint16_t)a,(uint16_t)b},{1,1},{23,23}});
        init24.push_back(j);net24[j].demo+=12;
    }
    ifstream demo(prefix+".src",ios::binary);Visit24 x;
    while(demo.read((char*)&x,sizeof x)){
        int id=add24(undo24(x.code));if(id<0)continue;
        net24[id].demo+=x.wt;
        if(x.turn%11==0)states24.push_back(id);
    }
    cout<<"seed "<<net24.size()<<" starts "<<init24.size()<<" anchors "<<states24.size()<<endl;
    int startSize=net24.size();
    for(phase=0;phase<stages;phase++){
        auto t0=chrono::steady_clock::now();
        int limit=startSize+(capacity-startSize)*(phase+1)/stages;
        expand24(limit);
        bool final=phase==stages-1;
        {
          Edges24 graph(net24.size());graph.converge(final?140:phase?56:80);if(final)deadline24(graph,horizon,tail24);
        }
        cout<<fixed<<setprecision(4)<<"phase "<<phase;
        rollout24(final?8200:3500,limit+(capacity-startSize)/stages/4,final);
        cout<<"elapsed "<<chrono::duration<double>(chrono::steady_clock::now()-t0).count()<<endl;
    }
    export24(prefix);
}

