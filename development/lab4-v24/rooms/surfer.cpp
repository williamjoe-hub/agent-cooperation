// Exact viable-cycle search with physically separated work: one cook
// supplies both dividers, the other operates stoves, plates and delivery.
// Offline only. Uses the deterministic modal action for cycle discovery.
#include "flow.h"
using namespace flow;
namespace renewal {
constexpr int LIMIT=3810000,NHASH=1<<23;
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
    if(how>=3){
       ifstream f("rule.prior",ios::binary);Sample rec;
       while(f.read((char*)&rec,sizeof rec))if(rec.visits>=3)insert(decode(rec.key));
       for(auto [x,y]:starts)insert(State{0,{uint16_t(x),uint16_t(y)},{1,1},{23,23}});
    }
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
// Stochastic value refinement around a recurrent division of labor.
// The full modal graph supplies an optimistic tail estimate. Noisy transitions
// to unavailable states use a reservation value, never a zero-cost reset.
struct Noise {
    uint32_t other[5],best;
    float debt;
};
struct CSR {
    int index,head;
    uint8_t n,mode;
    float eps;
};
constexpr int HIGH=846000;
vector<CSR> range;
vector<Noise> trouble;
vector<float> shadow;
vector<int> active;
vector<unsigned> visit;
vector<uint8_t> keep;
vector<int> origins;
float discount=.996f,margin=.24f,mu;
int lookup(State z){
    if(!reduce(z))return 0;
    U k=encode(z);int h=hash64(k)&(NHASH-1);
    while(idx[h]&&key[idx[h]]!=k)h=(h+1)&(NHASH-1);
    return idx[h];
}
int projected(State z){
    int pr=lookup(z);if(pr&&shadow[pr]>-10.f)return pr;
    int b=z.s[1]/4;
    for(int a=0;a<4;a++){
        z.s[1]=4*b+a;int t=lookup(z);
        if(t&&shadow[t]>-10.f)return t;
    }
    return 0;
}
void collect(int i){
    if(i>0&&!keep[i]&&shadow[i]>-10.f&&active.size()<HIGH){
        active.push_back(i);keep[i]=1;
    }
}
inline float random_rate(int a){
    float p=model==0?.05f:model==1?.035f:.025f;
    if(a<0)p+=(1-p)*(a==-1?.15f:model==2?.1f:.25f);return p;
}
void compose(){
    for(int j=range.size();j<active.size();j++){
        int i=active[j];State z=decode(key[i]);
        int b=basic(z,model);float eps=random_rate(b);if(b<0)b=4;
        CSR r={i,int(trouble.size()),0,uint8_t(b),eps};
        for(int w=0;w<5;w++){
            unsigned u=path[i].link[w];if(!u)break;
            int k=u&0xffffffu;if(shadow[k]<-10.f)continue;
            int a=(u>>24)&7,sale=u>>27;
            if(shadow[k]+sale<shadow[i]-.42f)continue;
            Noise tr={};tr.best=u;
            for(int h=0;h<5;h++){
                if(h==b){tr.other[h]=k;continue;}
                State y=z;int rev=flow::advance(y,a,h);
                int v=projected(y);
                tr.other[h]=v;
                if(!v)tr.debt+=potential(y)-margin;
                tr.debt+=rev/discount;
            }
            trouble.push_back(tr);r.n++;
        }
        range.push_back(r);
    }
    cout<<" refinement "<<range.size()<<" edges "<<trouble.size()<<endl;
}
void refine(vector<float>&v,vector<float>&next,vector<uint8_t>&use,int horizon){
    vector<int> inverse(key.size());
    for(int j=0;j<range.size();j++)inverse[range[j].index]=j+1;
    for(int m=0;m<horizon;m++){
        for(auto &r:range){
            float hi=-90.f;int pick=-1;
            for(int t=0;t<r.n;t++){
                auto &e=trouble[r.head+t];unsigned core=e.best;
                float score=(1.f-r.eps)*((core>>27)+discount*v[core&0xffffffu]);
                const unsigned*j=e.other;
                score+=.2f*r.eps*discount*(v[j[0]]+v[j[1]]+v[j[2]]+v[j[3]]+v[j[4]]+e.debt);
                if(score>hi)hi=score,pick=(core>>24)&7;
            }
            if(pick>=0)next[r.index]=hi-mu,use[r.index]=pick;
        }
        for(auto&r:range)if(r.n)v[r.index]=next[r.index];
    }
}
void scatter(const vector<uint8_t>&use,int amount,int phase){
    int steps=0,roll=0,full=0,sales=0;
    for(int j=0;j<amount;j++){
        int i=(j%4==0||origins.empty())?1:origins[gen()%origins.size()];
        if(!i||use[i]>=6)continue;
        State z=decode(key[i]);int work=0,elapsed=0;
        for(int t=0;t<400;t++){
            if(!i||use[i]>=6)break;
            collect(i);visit[i]++;
            int a=use[i],b=basic(z,model);
            if(j%7==0&&randf()<.017f)a=gen()%5;
            if(randf()<random_rate(b))b=gen()%5;else if(b<0)b=4;
            int v=flow::advance(z,a,b);work+=v;
            i=projected(z);elapsed++;
            if(i&&key[i]!=encode(z))z=decode(key[i]);
        }
        if(elapsed==400)full++,sales+=work;
        steps+=elapsed;roll+=work;
    }
    cout<<" phase "<<phase<<" captured "<<float(steps)/amount<<" full "<<full<<" complete "<<float(sales)/max(1,full)<<" overall "<<400.f*roll/steps<<" active "<<active.size()<<endl;
}
void expand(int cap,int depth){
    int head=0,last=active.size();
    for(int layer=0;layer<depth&&active.size()<cap;layer++){
        int next=active.size();
        for(;head<next&&active.size()<cap;head++){
            int i=active[head];if(layer==0&&visit[i]<1)continue;
            State z=decode(key[i]);
            for(int m=0;m<5;m++){
                unsigned u=path[i].link[m];if(!u)break;
                int k=u&0xffffffu;if(shadow[k]<-10.f||shadow[k]+(u>>27)<shadow[i]-.23f)continue;
                collect(k);
                if(layer<2&&visit[i]>=3)for(int h=0;h<5;h++){
                    State y=z;flow::advance(y,(u>>24)&7,h);collect(projected(y));
                }
            }
        }
        last=active.size();
    }
}
void solve(int ticks,string target){
    int n=key.size();vector<uint8_t> use(n,255);
    vector<float> q(n),r(n);
    for(int i=1;i<n;i++)q[i]=potential(decode(key[i]));
    q[0]=r[0]=-90.f;
    for(int t=1;t<=ticks;t++){
        for(int i=1;i<n;i++){
            float hi=-90.f;int a=255;
            auto&u=path[i];
            for(int j=0;j<5;j++){
                unsigned v=u.link[j];if(!v)break;
                float x=float(v>>27)+discount*q[v&0xffffffu];
                if(x>hi)hi=x,a=(v>>24)&7;
            }
            r[i]=hi;use[i]=a;
        }
        q.swap(r);
        if(t%80==0||t==ticks)cout<<" tick "<<t<<" projection "<<400.f*(q[1]-potential(decode(key[1])))*(1-discount)/(1-powf(discount,t))<<endl;
    }
    shadow=q;
    float base=q[1]-potential(decode(key[1]));q[0]=0;
    mu=(model==1?10.68f:11.2f)/400.f;
    for(int i=1;i<n;i++){
        q[i]-=base;if(shadow[i]<-10.f)use[i]=255;
    }
    visit.assign(n,0);keep.assign(n,0);
    ifstream src("rule.prior",ios::binary);Sample rec;
    while(src.read((char*)&rec,sizeof rec)){
        State z=decode(rec.key);int k=projected(z);
        if(k&&use[k]<6&&rec.visits>=3)origins.push_back(k);
    }
    for(auto [x,y]:starts){
        State z{0,{uint16_t(x),uint16_t(y)},{1,1},{23,23}};
        int k=projected(z);if(k&&use[k]<6)origins.push_back(k);
    }
    range.reserve(HIGH+1);trouble.reserve(HIGH*5+2);
    cout<<" origins "<<origins.size()<<endl;
    for(int phase=0;phase<3;phase++){
        scatter(use,6400,phase);expand(135000+255000*phase,6);
        compose();refine(q,r,use,80+24*phase);
    }
    visit.assign(n,0);scatter(use,18400,3);
    ofstream out(target+".prior",ios::binary);int stored=0;
    for(int i:active)if(visit[i]&&use[i]<6){
        Sample rec={key[i],use[i],min(400u,8+visit[i])};
        out.write((char*)&rec,sizeof rec);stored++;
    }
    cout<<" stored "<<stored<<endl;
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
