// Deterministic best-response corridors used as an initialization for robust policy iteration.
#include "driver27.h"
struct Beam27{State z;int n;uint32_t link;float prior,rank;};
int roomvar=0;
inline float grade27(const State&z){
    float value=evaluate(z);
    if(roomvar&2){
        for(int j=0;j<np;j++){
            int p=pots[j],t=z.p[j];
            value+=min(3,23-t)*clamp(.016f*(cost[onions[0]][p]-6),-.08f,.08f);
            if(t<=20)value-=.013f*min(15,minX[p]);
        }
    }
    if(roomvar&4){
        float served=0;
        for(int j=0;j<np;j++){
            int p=pots[j],t=z.p[j];
            if(t>20)continue;
            int gap=100;
            for(int i=0;i<2;i++){
                int s=z.s[i],h=z.h[i];
                if(feeder[s])continue;
                int d=h==5?reach[p][s]:nearB[s]+cost[plates[0]][p]+(h==1?0:4);
                gap=min(gap,max(d,t+1)+minX[p]);
            }
            served+=.08f-.009f*min(27,gap);
        }
        value+=served;
    }
    return value;
}
inline int label27(const State&z){
    int a=min(23, int(z.p[0])),b=min(23, int(z.p[1]));
    auto band=[](int t){return t>=20?t-16:(t+5)/6;};
    return ((((band(a)*9+band(b))*6+(z.h[0]>>1))*6+(z.h[1]>>1))*3+!!z.items);
}
struct Local27{U key;int at,when;};
int main(int argc,char**argv){
    ios::sync_with_stdio(false);if(argc<10)return 1;
    string name=argv[1];int width=atoi(argv[2]);
    int g=atoi(argv[3]);roomvar=atoi(argv[4]);int spawn=atoi(argv[5]);
    maxItems=atoi(argv[6]);extendFlags=atoi(argv[7]);ownRole=atoi(argv[8]);
    int duration=atoi(argv[9]);int side=argc>10?atoi(argv[10]):0;
    gen.seed(483901+width+roomvar*542+g*17+spawn);
    setup();initGreedy();
    for(int c:floor_){
        int s=-1;
        for(int u=4*c;u<4*c+4;u++){
            if(board[mate[u]]==1){if(s<0)s=u;canonical[u]=s;}else canonical[u]=u;
        }
    }
    vector<State> starts;
    int x,y;
    while(cin>>x>>y){
        if(side&&(x/4%W<W/2)!=(side==1))continue;
        State z{0,{uint16_t(x),uint16_t(y)},{1,1},{23,23}};
        starts.push_back(z);
    }
    if(starts.empty())return 2;
    if(roomvar&1){fillGain=.207f;distGain=.016f;plateGain=.146f;stockGain=.104f;}
    if(roomvar&8){fillGain=.160f;stockGain=.05f;cookGain=.095f;distGain=.019f;}
    if(roomvar&16){fillGain=.215f;cookGain=.155f;stockGain=.152f;distGain=.018f;}
    if(roomvar&32){fillGain=.235f;cookGain=.10f;stockGain=.07f;distGain=.021f;}
    if(roomvar&64){fillGain=.185f;cookGain=.16f;stockGain=.032f;distGain=.010f;}
    vector<Beam27> layer={{starts[spawn%starts.size()],0,0,0.f,0.f}},queue;
    vector<uint32_t> parent;
    int cap=1;while(cap<width*550&&cap<(1<<25))cap<<=1;
    vector<U> tab(cap);int local=1;while(local<width*32)local<<=1;
    vector<Local27> codes(local);
    parent.reserve(size_t(duration)*width+3);queue.reserve(width*6);
    int best=0,finish=0;uint32_t target=0;
    int expanded=0;
    auto order=[](auto &a,auto&b){return a.rank>b.rank;};
    for(int t=1;t<=duration&&!layer.empty();t++){
        queue.clear();
        for(auto&u:layer){
            State z=u.z;int b=sample_rule(z,g,1.f);
            for(unsigned moves=legal(z);moves;moves&=moves-1){
                State q=z;int a=__builtin_ctz(moves);
                int n=u.n+dyn(q,a,b);
                if(q.items>>24)continue;
                U stamp=key(q);U hash=hash64(stamp);
                U mark=tab[hash&(cap-1)];
                if((mark&((U(1)<<58)-1))==stamp&&int(mark>>58)>=n)continue;
                Local27 &loc=codes[(hash>>17)&(local-1)];
                float p=u.prior*.984f+n;
                if(loc.when==t&&loc.key==stamp){
                    auto &top=queue[loc.at];
                    if(top.n>n||(top.n==n&&top.prior>=p))continue;
                    top={q,n,(u.link<<3)|uint32_t(a),p,0.f};
                }else{
                    loc={stamp,int(queue.size()),t};
                    queue.push_back({q,n,(u.link<<3)|uint32_t(a),p,0.f});
                }
            }
        }
        if(queue.empty())break;
        expanded+=queue.size();
        for(auto &u:queue){
            u.rank=u.n+grade27(u.z)+u.prior*.0011f+randf()*((roomvar&128)?.084f:.0037f);
        }
        if(int(queue.size())>width){
            if(roomvar&256){
                // Allocate some records per coordination state to prevent all candidates from
                // committing to the same pot in the first half of a long schedule.
                int sectors[10240]={};
                for(auto &u:queue){
                    int k=label27(u.z);
                    sectors[k]++;
                }
                for(auto &u:queue)u.rank-=.043f*logf(sectors[label27(u.z)]);
            }
            nth_element(queue.begin(),queue.begin()+width,queue.end(),order);
            queue.resize(width);
        }
        for(auto &u:queue){
            U stamp=key(u.z);
            tab[hash64(stamp)&(cap-1)]=stamp|(U(u.n)<<58);
            parent.push_back(u.link);u.link=parent.size()-1;
            if(u.n>best){best=u.n;finish=t;target=u.link;}
        }
        layer.swap(queue);
    }
    cout<<"solved "<<best<<" time "<<finish<<" expanded "<<expanded<<" cost "<<elapsed()<<endl;
    vector<int> act(finish);
    for(int i=finish-1;i>=0;i--){
        auto v=parent.at(target);act[i]=v&7;target=v>>3;
    }
    State z=starts[spawn%starts.size()];
    ofstream f(name+".demo",ios::binary);
    int n=0;cout<<z.s[0]<<" "<<z.s[1]<<" ";
    for(int i=0;i<finish;i++){
        Input row{key(z),i,ownRole};f.write((char*)&row,sizeof(row));
        int b=sample_rule(z,g,1.f);
        cout<<act[i]<<b;n+=dyn(z,act[i],b);
    }
    cout<<endl;if(n!=best)return 3;return 0;
}


