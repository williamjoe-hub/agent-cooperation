// Training-only exploration of high throughput cycles with a known reference policy.
// The partner gets its normal randomized action distribution in later evaluation.
#include "lib/counter24.h"
#include <algorithm>
#include <vector>
#include <iomanip>
using namespace std;
struct Part{
    State x; uint32_t prev; float merit; uint16_t served; uint8_t act;
};
struct Trace{U key;uint32_t prev;uint8_t act;};
vector<Trace> path;
int rpose[MAXS];
int limit,allow,spread,jitter,look;
uint32_t posmask;
vector<int> slots;
inline U key(const State& z){
    auto v=z;v.s[0]=rpose[v.s[0]];return code(v);
}
inline int actions(const State&z,int*aa){
    int s=z.s[0],h=z.h[0],q=0;
    auto touchable=[&](int t,bool turn){
        if(board[t]==2){
            int item=get(z.items,t);
            if(h==1)return item!=1;
            if(item!=1||z.items>>8*allow)return false;
            if(h==9&&!(spread&4))return false;
            if(useful[t]||spread&1)return true;
            bool busy=false,need=false;
            for(int j=0;j<np;j++)if(z.p[j]<=20)busy=true;else need=true;
            return h==5?!busy:!need;
        }
        if(board[t]==4&&h==1)return true;
        if(board[t]==6&&h==1)return true;
        return valid(z,0,t,turn);
    };
    if(touchable(mate[s],false))aa[q++]=5;
    for(int a=0;a<4;a++){
        int v=nxt[s][a];
        if(v/4!=s/4||(v!=s&&touchable(mate[v],true)))aa[q++]=a;
    }
    aa[q++]=4;return q;
}
inline float merit24(const State&z,int amount){
    float val=evaluate(z)+amount;
    if(spread&2){
        for(int j=0;j<np;j++){
            int t=z.p[j];
            if(t<=20)val+=.055f*(20-t)/20.f+.08f;
        }
        if(z.h[0]==5&&z.h[1]==5)val-=.10f;
    }
    if(jitter)val+=.0005f*jitter*randf();
    return val;
}
int main(int argc,char**argv){
    ios::sync_with_stdio(false);
    assert(argc==10);
    string out=argv[1];style=atoi(argv[2]);ownRole=atoi(argv[3]);limit=atoi(argv[4]);
    allow=atoi(argv[5]);spread=atoi(argv[6]);jitter=atoi(argv[7]);look=atoi(argv[8]);
    gen.seed(18516+atoi(argv[9]));
    assert(allow>=0&&allow<=3);
    int n;cin>>n;clearBoard();prepare();
    for(int c:floor_){
        int r=-1;
        for(int s=4*c;s<4*c+4;s++){
            if(board[mate[s]]==1){if(r<0)r=s;rpose[s]=r;}
            else rpose[s]=s;
        }
    }
    vector<Part> v,q;
    for(auto [s0,s1]:starts){
        State z{0,{(uint16_t)s0,(uint16_t)s1},{1,1},{23,23}};
        if(!feeder[s0]&&feeder[s1]&&look==1)continue;
        if(feeder[s0]&&!feeder[s1]&&look==2)continue;
        v.push_back({z,0,0.f,0,0});
    }
    size_t sz=1;while(sz<size_t(limit)*12+5000)sz*=2;
    posmask=sz-1;slots.resize(sz,-1);
    q.reserve(limit*6+5000);path.reserve(size_t(limit)*404);
    int record=0;vector<int> best,times;
    auto order=[](const Part&x,const Part&y){return x.merit>y.merit;};
    for(int t=0;t<400;t++){
        if(v.size()>unsigned(limit)){
            nth_element(v.begin(),v.begin()+limit,v.end(),order);v.resize(limit);
        }
        fill(slots.begin(),slots.end(),-1);q.clear();
        for(auto&u:v){
            auto&z=u.x;
            unsigned p=path.size();
            path.push_back({code(z),u.prev,u.act});
            int b=intent(z);if(b<0)b=4;
            int aa[6],na=actions(z,aa);
            for(int i=0;i<na;i++){
                int a=aa[i];State y=z;int r=dyn(y,a,b);int served=u.served+r;
                if(y.items>=0x1000000u)continue;
                U h=key(y);uint32_t idx=hash64(h)&posmask;
                while(slots[idx]!=-1&&key(q[slots[idx]].x)!=h)idx=(idx+1)&posmask;
                int j=slots[idx];
                if(j>=0&&q[j].served>=served)continue;
                auto val=Part{y,p,merit24(y,served),uint16_t(served),uint8_t(a*6+b)};
                if(j>=0)q[j]=val;
                else{slots[idx]=q.size();q.push_back(val);}
                if(served>record){
                    record=served;times.push_back(t+1);best.push_back(path.size());
                    path.push_back({code(y),p,val.act});
                }
            }
        }
        q.swap(v);
        if(v.empty())break;
    }
    ofstream dst(out);
    for(int u=0;u<(int)times.size();u++){
        dst<<u+1<<" "<<times[u];
        vector<Trace> r;int j=best[u];
        for(int e=0;e<=times[u];e++){r.push_back(path[j]);j=path[j].prev;}
        reverse(r.begin(),r.end());
        for(auto&entry:r)dst<<" "<<entry.key<<","<<int(entry.act);
        dst<<endl;
    }
    cout<<"actor "<<ownRole<<" style "<<style<<" events "<<path.size()<<" capacity "<<limit<<" orders "<<record<<" at";
    for(int j:times)cout<<" "<<j;
    cout<<endl;
}

