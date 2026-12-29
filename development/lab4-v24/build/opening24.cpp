// Offline teacher planner for fixed behavior policies. All states are local simulation states.
#include "lib/counter24.h"
#include <iomanip>
#include <sstream>
struct TraceWord{uint64_t key;uint32_t frequency,ordinal;};
int versatile,stockCap;
float tilt24;
int nextSteps(const State&z,int*actions){
    int n=0,s=z.s[0],h=z.h[0];
    auto use=[&](int c,bool turning){
        if(board[c]!=2)return valid(z,0,c,turning);
        if(h==1)return get(z.items,c)!=1;
        if(get(z.items,c)!=1 || (z.items>>(stockCap*8)) || h==9)return false;
        if(versatile>=1)return true;
        bool needed=false;
        for(int j=0;j<np;j++)needed|=(h==3)==(z.p[j]>20);
        return useful[c] || !needed || feeder[s];
    };
    if(use(mate[s],0)){
        actions[n++]=5;
        if(h==9)return n;
    }
    for(int b=0;b<4;b++){
        int u=nxt[s][b];
        if(s/4!=u/4||(u!=s&&use(mate[u],1)))actions[n++]=b;
    }
    actions[n++]=4;
    return n;
}
vector<int> findpath(State start,int width,int depth){
    vector<Node> beam(1),sink;
    vector<vector<Link>> log;log.reserve(depth);
    beam[0].z=start;
    ++epoch;
    for(int t=0;t<depth;t++){
        sink.clear();
        for(int k=0;k<int(beam.size());k++){
            Node &u=beam[k];int actions[6];int n=nextSteps(u.z,actions);
            int b=intent(u.z);if(b<0)b=4;
            for(int ai=0;ai<n;ai++){
                int a=actions[ai];
                Node z=u;
                z.reward+=dyn(z.z,a,b);
                if(z.z.items>=0x1000000u)continue;
                U key=code(z.z);auto &r=seen[hash64(key)&(seen.size()-1)];
                if(r.epoch==epoch&&r.id==key&&r.reward>=z.reward)continue;
                r={key,z.reward,epoch};z.area+=z.reward;z.acts=a;z.from=k;
                float v=evaluate(z.z);
                z.rank=z.reward+v+z.area*tilt24;
                if(t+1==depth)z.rank=z.reward+.33f*v+.00015f*z.area;
                sink.push_back(z);
            }
        }
        if(sink.empty())break;
        if(sink.size()>size_t(width)){
            nth_element(sink.begin(),sink.begin()+width,sink.end(),[](const Node&x,const Node&y){return x.rank>y.rank;});
            sink.resize(width);
        }
        log.emplace_back();auto &last=log.back();last.reserve(sink.size());
        for(auto&v:sink)last.push_back({v.from,v.acts});
        beam.swap(sink);
    }
    int i=int(max_element(beam.begin(),beam.end(),[](const Node&x,const Node&y){return x.rank<y.rank;})-beam.begin());
    vector<int> path(log.size());
    for(int t=log.size()-1;t>=0;t--){path[t]=log[t][i].acts;i=log[t][i].from;}
    return path;
}
int main(int argc,char**argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    int width=atoi(argv[1]),games=atoi(argv[2]);
    style=atoi(argv[3]);versatile=atoi(argv[4]);stockCap=atoi(argv[5]);
    tilt24=atof(argv[6]);int pass=atoi(argv[7]);int offset=atoi(argv[8]);
    prepare();
    gen.seed(886240+pass);
    seen.resize(1<<21);
    for(int i=0;i<games;i++){
        auto [s,q]=starts[(offset+i*43)%starts.size()];
        ownRole=(i+pass)%2;
        State z{0,{(uint16_t)s,(uint16_t)q},{1,1},{23,23}};
        if(pass>=1){
            fillGain=.135f+.064f*randf();
            plateGain=.083f+.05f*randf();
            cookGain=.19f+.11f*randf();distGain=.008f+randf()*.009f;
            stockGain=.05f+randf()*.076f;
        }
        vector<int> path=findpath(z,width,400);
        int score=0;string ours,theirs;
        vector<int> times;
        for(int a:path){
            int b=intent(z);if(b<0)b=4;
            int r=dyn(z,a,b);score+=r;
            ours+=char('0'+a);theirs+=char('0'+b);
            while(r-->0)times.push_back(ours.size());
        }
        cout<<s<<" "<<q<<" "<<ownRole<<" "<<score<<" "<<ours<<" "<<theirs;
        for(int t:times)cout<<" "<<t;
        cout<<endl;
    }
}


