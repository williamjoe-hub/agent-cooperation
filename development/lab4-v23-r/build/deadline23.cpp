// A finite-horizon feedback controller with a long-run warm start.
// Branch values are deliveries through the exact remaining time. Compile only
// the nonstationary decisions that survive stochastic forward reachability.
#include "seed22.h"
struct Edge22 {int lo,hi; float reward,drop; int a;};
struct EdgeMass22 {int child;float prob;};
constexpr int T=400;
struct Policy22 {U key;unsigned act;unsigned use;};
void deadline(string name, const vector<int>& starts0,const vector<int>& anchors){
    size_t n=net.size();
    vector<int> heads(n+1);
    vector<Edge22> moves;
    vector<EdgeMass22> prob;
    moves.reserve(4*n);prob.reserve(13*n);
    vector<float> v(n),w(n);
    vector<unsigned char> best((T+1)*n);
    vector<int> visits(n);
    for(size_t i=0;i<n;i++){
        const auto &node=net[i];heads[i]=moves.size();
        v[i]=.0001f*node.prior;
        int commands[6],nc=legal21(node.z,commands);
        for(int l=0;l<nc;l++){
            int a=commands[l];Edge22 edge{(int)prob.size(),0,0,0,a};
            for(int b=0;b<6;b++){
                float p=node.prob[b];if(p<.00005f)continue;
                State z=node.z;
                int r=dyn(z,a,b);edge.reward+=p*r;
                int j=lookup21(z);
                if(j>=0){
                    if((int)prob.size()>edge.lo&&prob.back().child==j)prob.back().prob+=p;
                    else prob.push_back({j,p});
                }else edge.drop+=p;
            }
            if(edge.drop>.66f && edge.reward<.10f){prob.resize(edge.lo);continue;}
            edge.hi=prob.size();moves.push_back(edge);
        }
        best[i]=node.act>=0?node.act:4;
    }
    heads[n]=moves.size();
    for(int h=1;h<=T;h++){
        for(int i=0;i<(int)n;i++){
            float mx=-100.f;
            int winner=best[i];
            for(int j=heads[i];j<heads[i+1];j++){
                auto &e=moves[j];
                float q=e.reward+e.drop*max(0.f,cost21*(h-28)-.21f);
                for(int k=e.lo;k<e.hi;k++)q+=prob[k].prob*v[prob[k].child];
                float adj=(e.a==best[i])?0.f:-.000008f;
                if(q+adj>mx){mx=q+adj;winner=e.a;}
            }
            w[i]=(mx<-.1f)?max(0.f,cost21*(h-30)):mx;
            best[h*n+i]=winner;
        }
        v.swap(w);
    }
    vector<Policy22> output;
    vector<unsigned char> used(n*(T+1));
    int total=0,miss=0,done=0;
    // Train with desynchronized starts and perturbations. No private game
    // numbers, starting seeds or policies are used during deployment.
    for(int e=0;e<16000;e++){
        int id=starts0[gen()%starts0.size()];
        if(e%4==0&&!anchors.empty())id=anchors[gen()%anchors.size()];
        State z=net[id].z;
        int duration=(e<8500)?400:150+gen()%250;
        int r=0;
        for(int h=duration;h>0;h--){
            auto &u=net[id];
            if(u.act<0)break;
            int act=u.act;
            if(h<=T&&z.items<65536u){
                act=best[h*n+id];if(used[h*n+id]<255)used[h*n+id]++;
            }
            visits[id]++;
            if(e>=4800&&randf()<.014f)act=gen()%5;
            int b=0;float q=randf();while(b<5&&q>u.prob[b]){q-=u.prob[b];b++;}
            r+=dyn(z,act,b);id=lookup21(z);
            if(id<0){if(e<2600)miss++;break;}
            if(h==1&&e<2600){total+=r;done++;}
        }
    }
    for(int i=0;i<(int)n;i++){
        if(net[i].act<0)continue;
        U key=keyOf(net[i].z);
        int freq=visits[i]+net[i].live+net[i].count;
        if(freq || net[i].z.items==0)
            output.push_back({key,(unsigned)net[i].act,(unsigned)freq});
        if(net[i].z.items>=65536u)continue;
        for(int h=1;h<=T;h++){
            int j=h*n+i;
            if(used[j]>=2 &&best[j]!=net[i].act)
                output.push_back({key|((U)h<<55),best[j],used[j]});
        }
    }
    sort(output.begin(),output.end(),[](auto&x,auto&y){return x.key<y.key;});
    cout<<"compiled "<<output.size()<<" misses "<<miss<<" completed "<<done<<" yield "<<(float)total/max(1,done)<<endl;
    ofstream f(name+".data",ios::binary);f.write((char*)output.data(),output.size()*sizeof(Policy22));
}
#include "start22.h"

