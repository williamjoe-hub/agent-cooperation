// Offline event-level beam for a feeder and a cook on disconnected floors.
#include <iostream>
#include <cstdint>
#include <cmath>
#include <vector>
#include <unordered_set>
#include <algorithm>
using namespace std;
using u64=uint64_t;
struct S{
    int16_t l,r,m[2],slot[9];
    int lp,rp,a,b,producedO,producedB,orders;
    int parent,pair;
    float score;
};
int d[128][128],h,t,p[2],goal,src[2],c[10],n;
uint64_t rng=1;
float uniform(){
    rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;
    return float(rng&65535)/65535.f;
}
int main(){
    int w,limit,delay,seed;
    float cost,chance,noise,lag;
    cin>>w>>limit>>delay>>seed>>cost>>chance>>noise>>lag;
    rng=seed+4;
    cin>>n>>goal>>p[0]>>p[1]>>src[0]>>src[1];
    for(int i=0;i<n;i++)cin>>c[i];
    int m;cin>>m;
    while(m--){int i,j,t;cin>>i>>j>>t;d[i][j]=t;}
    vector<S> beam(1),ex;
    beam[0].m[0]=beam[0].m[1]=-3;
    vector<vector<pair<int,int>>> history;
    unordered_set<u64> seen;
    seen.reserve(w*20);
    auto add=[&](S x,int parent,int pair){
        u64 key=(x.lp*109+x.rp)*4+x.a-x.b;
        for(int i=0;i<2;i++)key=key*32+(x.m[i]<0?24+x.m[i]:max(0,x.m[i]-x.r));
        key=key*71+x.l-x.r;
        for(int i=0;i<n;i++){
            int val=x.slot[i];
            if(val<0)val=val<-500?(-val-500<=x.r?-2:val):(-val<=x.r?-1:val);
            else val=max(0,val-x.l);
            key=key*61+val;
        }
        if(!seen.insert(key).second)return;
        int leftCnt=x.producedO+x.producedB;
        int rightCnt=x.orders*4+(x.m[0]>=0?3:x.m[0]+3)+(x.m[1]>=0?3:x.m[1]+3);
        int plates=x.producedB-x.orders;
        float waiting=0;
        for(int j=0;j<2;j++)if(x.m[j]>=0)waiting+=max(0,x.m[j]-x.r)*.08f;
        float tm=x.r-cost*(x.orders-rightCnt*.25f);
        x.score=.5f*(tm+x.l)+lag*abs((tm-8.2f*rightCnt)-(x.l-8.2f*leftCnt))+noise*uniform()+waiting;
        if(x.producedB>x.producedO/3+1)x.score+=4;
        x.parent=parent;x.pair=pair;
        ex.push_back(x);
    };
    for(int t=0;t<limit*8;t++){
        ex.clear();seen.clear();
        for(int j=0;j<int(beam.size());j++){
            S z=beam[j];
            int held=z.a+z.b;
            if(held<4 && (z.l<=z.r+7 || !held || uniform()<chance)){
                for(int a=0;a<2;a++){
                    if((a?z.producedB:z.producedO)>=(a?1:3)*limit)continue;
                    if(a && z.b>=2)continue;
                    for(int y=0;y<n;y++){
                        if(z.slot[y]<0)continue;
                        S q=z;
                        int arrive=z.l+d[z.lp][src[a]]+d[src[a]][c[y]];
                        q.l=max(arrive,int(z.slot[y])+1);
                        q.slot[y]=-q.l-500*a;
                        q.lp=c[y];
                        if(a){q.b++;q.producedB++;}else{q.a++;q.producedO++;}
                        add(q,j,a*10+y);
                    }
                }
            }
            for(int y=0;y<n;y++)if(z.slot[y]<0){
                int a=z.slot[y]<-500;
                int pick=max(z.r+d[z.rp][c[y]],-z.slot[y]-a*500+delay);
                for(int pot=0;pot<2;pot++)if((z.m[pot]>=0)==a){
                    S q=z;
                    q.r=max(pick+d[c[y]][p[pot]],int(z.m[pot]));
                    q.rp=p[pot];
                    q.slot[y]=pick;
                    if(a){
                        q.r+=d[p[pot]][goal];q.rp=goal;
                        q.orders++;q.b--;q.m[pot]=-3;
                    }else{
                        q.a--;
                        if(++q.m[pot]==0)q.m[pot]=q.r+20;
                    }
                    add(q,j,20+pot*10+y);
                }
            }
        }
        if(ex.empty())break;
        auto cmp=[](const S&a,const S&b){return a.score<b.score;};
        if(int(ex.size())>w){
            nth_element(ex.begin(),ex.begin()+w,ex.end(),cmp);ex.resize(w);
        }
        sort(ex.begin(),ex.end(),cmp);
        history.emplace_back();
        for(auto&x:ex)history.back().push_back({x.parent,x.pair});
        beam.swap(ex);
        if(t%8==7){
            int mi=-1;
            for(int i=0;i<int(beam.size());i++)if(beam[i].orders==(t+1)/8 && (mi==-1 || beam[i].r<beam[mi].r))mi=i;
            if(mi<0)continue;
            cout<<beam[mi].orders<<" "<<beam[mi].r;
            vector<int> acts;
            for(int u=t;u>=0;u--){auto [id,pair]=history[u][mi];acts.push_back(pair);mi=id;}
            reverse(acts.begin(),acts.end());
            for(int a:acts)cout<<" "<<a;
            cout<<"\n";
        }
    }
}


