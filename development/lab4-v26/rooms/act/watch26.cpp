// Offline planning on the public kitchen. Reached jobs get stochastic teammate branches.
#include "transit26.cpp"
#include <unordered_set>
using namespace std;
struct Outcome26{int dst;float p;B dt,t1,t2,pad;};
static vector<int> demand,start26;
static vector<Outcome26> cases26;
static vector<pair<int,int>> originals;
static vector<int> anchors;
static int noises=0;
static float eps26;
static int hour26;
static int option26;
static bool allowed26(const World&z,int a){
    if(a==12){
        if(!(option26&32))return false;
        int p=z.pose[0]/4,t=z.pose[1]/4;
        return (p%9==2||p%9==4)&&z.hand[0]==3&&t%9>=4&&z.hand[1]==1;
    }
    if((a==1||a==2)&&z.hand[0]==5)return z.stage[a==1]<=20;
    if(a==3&&!(z.hand[1]==3||z.stage[0]<=20&&z.stage[1]<=20))return false;
    return can26(z,a);
}
static bool sail26(const World&before,int job,Arc&arc,int noise_at=0,int actual=4){
    all[0]=before;auto&z=all[0];
    int c=job==12?-1:task[job],h=z.hand[0],paid=0,paid2=0;
    for(int t=1;t<=25;t++){
        if(job>=5&&job<12&&z.stock[c]!=before.stock[c])return false;
        int s=z.pose[0],q=z.pose[1],a=4;
        int r=noise_at<0?partner26(z,1,current_style+1):noise_at==t?actual:greedy26(z,1,current_style);
        if(r<0)r=4;
        if(job!=12){
            auto u=paths(s)[c];
            a=u.first;
            if(a==5&&board[c]==8&&h==5&&z.stage[pot[c]]>0)a=4;
            if(a<4&&adj[s][a]/4==q/4&&adj[q][r]/4==q/4){
                auto f=paths(s,q/4)[c];
                if(f.d<90&&f.d<=u.d+4)a=f.first;
            }
        }
        B actions[]={B(a),B(r)},raw[2][NF];
        move24(actions,raw[0]);
        if(raw[0][5]+raw[1][5]){if(!paid)paid=t;else paid2=t;}
        if(z.hand[0]!=h||job==12){
            Arc e={-1,B(job),B(t),B(paid),B(paid2)};arc=e;return true;
        }
        if(a==5||raw[0][8]&&z.pose[1]==q&&z.pose[0]==s&&raw[1][9])return false;
        if(z.hand[0]==3&&c==32&&z.stage[1]<=20)return false;
    }
    return false;
}
static void widen26(size_t first){
    for(size_t j=first;j<nodes.size();j++){
        auto z=unpack26(nodes[j].key);
        int a0=int(edges.size());
        for(int a=0;a<=12;a++)if(allowed26(z,a)){
            Arc e;if(!sail26(z,a,e))continue;
            int to=visit26(code26(all[0]));
            if(to>=0){e.to=to;edges.push_back(e);}
        }
        nodes[j].start=a0;nodes[j].count=int(edges.size())-a0;
    }
    demand.resize(nodes.size());
}
static int anchor26(){
    int p=anchors[rg()%anchors.size()];
    if(rg()%4==0)return p;
    auto z=unpack26(nodes[p].key);
    for(int t=0;t<16;t++){
        int j=anchors[rg()%anchors.size()];z=unpack26(nodes[j].key);
        if((z.hand[1]==3&&z.stage[1]==23)||(z.hand[1]==1&&z.stage[1]==22))return j;
    }
    return p;
}
static int warm26(int reps){
    int n0=int(nodes.size()),full=0;
    for(int ep=0;ep<reps;ep++){
        int id=anchor26(),t=0,go=300+int(rg()%225);
        while(t<go){
            if(id<0||id>=n0)break;
            demand[id]++;
            auto &v=nodes[id];
            if(v.best>12)break;
            int job=v.best;
            if(v.count>1&&rand25()<.011f)job=edges[v.start+rg()%v.count].job;
            auto z=unpack26(v.key);
            Arc e;
            if(!sail26(z,job,e,-1))break;
            id=visit26(code26(all[0]));t+=e.dt;
        }
        full+=t>=go;
    }
    return full;
}
static void choices26(int maxSelected,int minVisits){
    int n0=int(nodes.size()),m0=int(edges.size());
    vector<int> selected(n0);
    iota(selected.begin(),selected.end(),0);
    auto byDemand=[](int a,int b){return demand[a]>demand[b];};
    sort(selected.begin(),selected.end(),byDemand);
    cases26.clear();originals.assign(m0,{0,0});
    int first=0;
    for(int j:selected){
        if(first++>=maxSelected||demand[j]<minVisits)break;
        Vertex v=nodes[j];
        auto z=unpack26(v.key);
        for(int u=v.start;u<v.start+v.count;u++){
            auto e=edges[u];int job=e.job;
            int bp=int(cases26.size());float p=1.f;
            for(int at=1;at<=e.dt;at++){
                float w=p*eps26*.2f;p*=1.f-eps26;
                for(int b=0;b<5;b++){
                    Arc q;
                    int dst=-1;
                    if(sail26(z,job,q,at,b))dst=visit26(code26(all[0]));
                    if(dst<0){dst=e.to;q=e;q.dt=B(min<int>(29,q.dt+3));}
                    int i=bp;
                    for(;i<cases26.size();i++){
                        auto&l=cases26[i];
                        if(l.dst==dst&&l.dt==q.dt&&l.t1==q.paid&&l.t2==q.paid2){l.p+=w;break;}
                    }
                    if(i==cases26.size())cases26.push_back({dst,w,q.dt,q.paid,q.paid2,0});
                }
            }
            cases26.push_back({e.to,p,e.dt,e.paid,e.paid2,0});
            originals[u]={bp,int(cases26.size())};
        }
    }
    widen26(n0);
    originals.resize(edges.size(),{0,0});
}
inline float objective26(int u){
    const auto&e=edges[u];
    auto tt=originals[u];
    auto score=[&](int dst,int dt,int first,int second){
        return discount[dt]*nodes[dst].value+(first?discount[first]:0.f)+(second?discount[second]:0.f);
    };
    float base=score(e.to,e.dt,e.paid,e.paid2);
    if(tt.first==tt.second)return base;
    float value=0;
    for(int m=tt.first;m<tt.second;m++){
        auto&v=cases26[m];
        value+=v.p*(nodes[v.dst].value>0?score(v.dst,v.dt,v.t1,v.t2):base*.978f);
    }
    return value;
}
static int revisit26(int maxit,float limit){
    int epoch;
    for(epoch=0;epoch<maxit;epoch++){
        float delta=0;
        for(int j=int(nodes.size())-1;j>=0;j--){
            auto&v=nodes[j];
            int k=255;float top=0.f;
            for(int u=v.start;u<v.start+v.count;u++){
                float a=objective26(u);
                if(a>top){k=edges[u].job;top=a;}
            }
            delta=max(delta,fabsf(top-v.value));v.value=top;v.best=k;
        }
        if(delta<limit)break;
    }
    return epoch;
}
static vector<Key> finish26(int horizon,int maxRows){
    vector<Key> result;
    if(horizon<=0)return result;
    int n=int(nodes.size());
    vector<float> v(size_t(n)*32,0.f);
    for(int t=1;t<=horizon;t++){
        float*head=v.data()+size_t(t&31)*n;
        auto score=[&](int dst,int dt,int first,int second){
            float y=float(first&&first<=t)+float(second&&second<=t);
            if(t>dt)y+=v[size_t((t-dt)&31)*n+dst];
            return y;
        };
        for(int j=0;j<n;j++){
            auto&node=nodes[j];
            float top=0.f,prior=0.f;int k=255;
            for(int u=node.start;u<node.start+node.count;u++){
                auto&e=edges[u];auto r=originals[u];
                float y=0.f;
                if(r.first==r.second)y=score(e.to,e.dt,e.paid,e.paid2);
                else for(int l=r.first;l<r.second;l++){
                    auto&o=cases26[l];
                    y+=o.p*score(o.dst,o.dt,o.t1,o.t2);
                }
                if(y>top)k=e.job,top=y;
                if(e.job==node.best)prior=y;
            }
            head[j]=top;
            if(k!=node.best&&k<255&&top-prior>.003f&&demand[j]>0&&result.size()<maxRows){
                result.push_back((node.key<<16)|(Key(t)<<8)|k);
            }
        }
    }
    return result;
}
PUBLIC int watch26(int style,int option,int maxnodes,float gamma,int iters,int reps,int take,int horizon,int maxrows,Key *keys,Key*ends,int*stats){
    prepare26(style,option,gamma);
    eps26=style==0?.042f:.035f;
    option26=option;
    ids.clear();edges.clear();nodes.clear();demand.clear();anchors.clear();
    cap=maxnodes;ids.reserve(cap);rg.seed(7124568);
    for(int pos=0;pos<length;pos++)if(board[pos]==1&&pos!=10)for(int a=0;a<4;a++)for(int g:{1,3})for(int stage:{22,23}){
        World z{};
        z.pose[0]=43;z.pose[1]=4*pos+a;z.hand[0]=3;z.hand[1]=g;
        z.stage[0]=23;z.stage[1]=stage;
        anchors.push_back(visit26(code26(z)));
    }
    widen26(0);converge26(iters,.0003f);
    stats[0]=int(nodes.size());
    for(int epoch=0;epoch<5;epoch++){
        int begin=int(nodes.size());
        stats[epoch+1]=warm26(reps);
        widen26(begin);
        converge26(min(iters,85),.0007f);
    }
    stats[6]=int(nodes.size());
    choices26(take,1);
    stats[7]=int(nodes.size());stats[8]=int(cases26.size());
    converge26(105,.0005f);
    stats[9]=revisit26(iters,.0002f);
    int m=0;
    for(auto&v:nodes)if(v.best!=255)keys[m++]=(v.key<<8)|v.best;
    stats[10]=m;
    auto h=finish26(horizon,maxrows);
    copy(h.begin(),h.end(),ends);
    stats[11]=int(h.size());
    return 0;
}
