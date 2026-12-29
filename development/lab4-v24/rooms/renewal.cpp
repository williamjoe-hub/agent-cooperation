// Exact viable-cycle search with physically separated work: one cook
// supplies both dividers, the other operates stoves, plates and delivery.
// Offline only. Uses the deterministic modal action for cycle discovery.
#include "flow.h"
using namespace flow;
namespace renewal {
constexpr int LIMIT=7350000,NHASH=1<<24;
struct Row{uint32_t link[5];};
struct Sample{U key;uint32_t action,visits;};
int idx[NHASH];vector<U> key;
vector<Row> path;
int scope,variant,block;
inline int reduce(State &z){
    // Keep the other cook on the stove side after they reach it.
    int s=z.s[0],q=z.s[1],x=s/4%9,y=q/4%9;
    if(z.h[0]==5||z.h[0]==9)return 0;
    if(x>4&&!(scope>=1&&s/4==50))return 0;
    if(y<4&&!(scope>=2&&q/4==48))return 0;
    if(variant==1&&z.items>=0x1000000U)return 0;
    for(uint32_t box=z.items;box;box>>=8){
        int c=box&255;
        if(!shelf(c))return 0;
        if(variant==2&&c==41)return 0;
        if(variant==3&&(c==41||c==39))return 0;
    }
    if(block==1)z.s[1]=compressed[z.s[1]];
    if(block==2&&z.h[1]!=1)z.s[1]=compressed[z.s[1]];
    return 1;
}
int insert(State z){
    if(!reduce(z))return 0;
    U k=encode(z);int h=hash64(k)&(NHASH-1);
    while(idx[h]&&key[idx[h]]!=k)h=(h+1)&(NHASH-1);
    int i=idx[h];if(i)return i;
    if(key.size()>=LIMIT)return 0;
    idx[h]=i=key.size();key.push_back(k);return i;
}
void build(int how){
    State initial{0,{uint16_t(43),uint16_t(4*31+2)},{1,1},{23,19}};
    if(how==1)initial=State{0,{uint16_t(43),uint16_t(4*31+2)},{1,1},{23,22}};
    if(how==2)initial=State{0,{uint16_t(4*29+2),uint16_t(4*31+2)},{1,1},{23,19}};
    put(initial.items,21,3);
    if(how==1)put(initial.items,30,3);
    if(how==2)put(initial.items,12,3);
    key.reserve(LIMIT);path.reserve(LIMIT);
    key.push_back(0);path.emplace_back();assert(insert(initial)==1);
    size_t edges=0;
    for(int i=1;i<key.size();i++){
        State z=decode(key[i]);int a[6],n=options(z,a);
        int b=basic(z,model);if(b<0)b=4;
        Row row={};int cnt=0;bool cut=false;
        for(int j=0;j<n;j++){
            State y=z;int reward=flow::advance(y,a[j],b);
            int k=insert(y);if(!k||k==i)continue;
            bool duplicate=false;for(int t=0;t<cnt;t++)if((row.link[t]&0xffffffu)==k)duplicate=true;
            if(duplicate)continue;
            if(cnt==5){cut=true;break;}
            row.link[cnt++]=uint32_t(k)|(a[j]<<24)|(reward<<27);
        }
        assert(!cut);
        path.push_back(row);edges+=cnt;
        if(i%500000==0)cout<<" built "<<i<<" pending "<<key.size()-i<<endl;
    }
    cout<<" reachable "<<key.size()<<" branches "<<edges<<endl;
}
void solve(int ticks,string target){
    int n=key.size();
    vector<int16_t> v(n),next(n);
    vector<uint8_t> use(n,255);
    v[0]=-10000;
    float discount=.998f;
    vector<float> q(n),r(n);
    for(int i=1;i<n;i++)q[i]=potential(decode(key[i]));
    q[0]=r[0]=-90.f;
    int count=0;
    for(int t=1;t<=ticks;t++){
        for(int i=1;i<n;i++){
            float rank=-90.f;int a=255;
            auto&u=path[i];
            for(int j=0;j<5;j++){
                unsigned link=u.link[j];if(!link)break;
                float val=float(link>>27)+discount*q[link&0xffffffu];
                if(val>rank)rank=val,a=j;
            }
            r[i]=rank;use[i]=a;
        }
        q.swap(r);
        if(t%80==0||t==ticks)cout<<" tick "<<t<<" projection "<<400.f*(q[1]-potential(decode(key[1])))*(1-discount)/(1-powf(discount,t))<<endl;
    }
    ofstream out(target+".prior",ios::binary);
    int id=1,last=0,orders=0;
    vector<int>record(n,-1);
    for(int t=0;t<1300;t++){
        if(record[id]>=0){
            cout<<" renewal "<<record[id]<<" duration "<<t-record[id]<<" count "<<orders-last<<" throughput "<<(400.f*(orders-last)/(t-record[id]))<<endl;break;
        }
        record[id]=t;
        if(use[id]==255){cout<<" no continuation"<<endl;break;}
        unsigned link=path[id].link[use[id]];
        State z=decode(key[id]);int a=(link>>24)&7,b=basic(z,model);if(b<0)b=4;
        Sample sample={key[id],uint32_t(a),250};
        out.write((char*)&sample,sizeof sample);
        if(a==5||b==5){
            cout<<" t "<<t<<" pair "<<z.s[0]/4<<"/"<<z.s[1]/4<<" action "<<a<<"/"<<b<<" hands "<<int(z.h[0])<<"/"<<int(z.h[1])<<" pots "<<int(z.p[0])<<"/"<<int(z.p[1])<<" shelf "<<z.items<<" reward "<<(link>>27)<<endl;
        }
        orders+=link>>27;id=link&0xffffffu;
        if(record[id]>=0){
            int k=1;
            for(int j=0;j<record[id];j++){
                unsigned v=path[k].link[use[k]];
                k=v&0xffffffu;last+=v>>27;
            }
        }
    }
}
}
int main(int argc,char**argv){
    using namespace renewal;
    ios::sync_with_stdio(false);cin.tie(nullptr);
    assert(argc>=10);
    init(argv[1],4,atoi(argv[2]),atoi(argv[3]));
    scope=atoi(argv[4]);variant=atoi(argv[5]);block=atoi(argv[6]);
    build(atoi(argv[7]));int t=atoi(argv[8]);
    if(t)renewal::solve(t,argv[9]);
}
