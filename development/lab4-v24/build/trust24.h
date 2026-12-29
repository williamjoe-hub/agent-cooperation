struct Conditioned24{
    Edges24&g;
    int n;
    using Vector = array<float, COHORT>;
    using Counts = array<uint32_t,COHORT>;
    vector<Vector> delta,tmp,weights;
    vector<Counts> counts;
    vector<int> select,active,marks;
    explicit Conditioned24(Edges24&graph):g(graph),n(net24.size()),delta(n+1),tmp(n+1),weights(n),counts(n),select(n,-1),marks(n){
        for(int j=0;j<n;j++){
            for(int t=g.start[j];t<g.start[j+1];t++)
                if(g.steps[t].a==net24[j].best)select[j]=t;
        }
        assert(members24.size()==net24.size());
    }
    void collect(int per, int epoch){
        for(auto&cnt:counts)for(auto&c:cnt)c/=3;
        vector<double>scores;
        int misses=0,total=0;double rateSum=0,rates=0;
        for(int i=0;i<COHORT;i++){
            double delivered=0,rounds=0;int zero=0,won=0,done=0;
            for(int e=0;e<per;e++){
                int id=init24[gen()%init24.size()];
                bool primary=e%4!=1||states24.empty();
                if(!primary)id=states24[gen()%states24.size()];
                int t=0,d=0,lazy=0;
                for(;t<400&&id>=0;t++){
                    int edge=select[id];if(edge<0)break;
                    auto&u=net24[id];auto&move=g.steps[edge];
                    int b=sampleDis24(members24[id].p[i]);
                    counts[id][i]++;
                    int y=(move.a==5&&u.z.h[0]==9&&board[mate[u.z.s[0]]]==7)
                         +(b==5&&u.z.h[1]==9&&board[mate[u.z.s[1]]]==7);
                    d+=y;
                    if(e%9==2 && randf()<.025f)
                       edge=g.start[id]+int(gen()%(g.start[id+1]-g.start[id]));
                    id=int(g.steps[edge].child[b])-1;
                    if(primary){delivered+=y;rounds++;}
                }
                if(primary){
                    total++;
                    if(t<400)misses++;
                    else{zero+=d==0;done++;won+=d;}
                }
            }
            float perf=400*delivered/max(1.,rounds);
            scores.push_back(perf);
            rateSum+=delivered;rates+=rounds;
            cout<<" "<<setprecision(2)<<perf<<"["<<zero<<"/"<<done<<"]";
        }
        active.clear();
        for(int j=0;j<n;j++){
            auto c=counts[j];
            int cnt=accumulate(c.begin(),c.end(),0);
            auto&u=net24[j];
            if(select[j]<0||(!cnt&&!u.demo&&!u.vis))continue;
            active.push_back(j);u.vis+=cnt/3;
            float sum=0;
            for(int i=0;i<COHORT;i++){
                float p=powf(c[i]+shrink24,.74f);
                sum+=p;weights[j][i]=p;
            }
            for(auto&x:weights[j])x=blend24/COHORT+(1.f-blend24)*x/sum;
        }
        cout<<" | epoch "<<epoch<<" mean "<<setprecision(4)<<400.*rateSum/rates<<" missed "<<misses<<"/"<<total<<" active "<<active.size()<<endl;
    }
    inline void eval(int j, int edge, float*out){
        auto&m=g.steps[edge];auto&u=net24[j];const auto&bank=members24[j];
        float fail=m.lost>.000001f?(m.base-m.immediate)/m.lost:-.32f;
        int mine=m.a==5&&u.z.h[0]==9&&board[mate[u.z.s[0]]]==7;
        int his=u.z.h[1]==9&&board[mate[u.z.s[1]]]==7;
        float r=mine-rate-g.values[j+1];
        if(m.a==4)r-=idle24*(u.z.h[0]==5?.26f:1.f);
        float base[6];
        for(int b=0;b<6;b++){
            auto id=m.child[b];
            base[b]=id?discount*g.values[id]:fail;
        }
        base[5]+=his;
        for(int i=0;i<COHORT;i++){
            auto*p=bank.p[i];
            float val=0;
            for(int b=0;b<6;b++)val+=p[b]*(base[b]+theta24*delta[m.child[b]][i]);
            out[i]=r+val*(1.f/255);
        }
    }
    void policyEval(int sweeps){
        for(int l=0;l<sweeps;l++){
            for(int j=0;j<n;j++){
               if(select[j]<0)continue;
               auto&x=tmp[j+1];
               eval(j,select[j],x.data());
               for(auto&v:x)v=max(-.69f,min(.52f,v));
            }
            tmp.swap(delta);
        }
    }
    void optimize(int epoch){
        int flips=0;
        for(int j:active){
            float maxscore=-1e8;
            auto&raw=net24[j];
            const float baseline=g.values[j+1]+rate;
            int action=select[j];
            Vector tmp;
            for(int e=g.start[j];e<g.start[j+1];e++){
                eval(j,e,tmp.data());
                float value=0;
                for(int i=0;i<COHORT;i++)value+=tmp[i]*weights[j][i];
                float prior=g.qvalue(g.steps[e],raw.p,g.values.data())-baseline;
                if(prior<-.064f&&e!=select[j])continue;
                value=.42f*value+.58f*prior;
                if(e==select[j])value+=.0028f+.00042f*epoch;
                if(value>maxscore){maxscore=value;action=e;}
            }
            if(action!=select[j]){
                flips++;select[j]=action;net24[j].best=g.steps[action].a;
            }
        }
        cout<<"policy updates "<<flips<<endl;
    }
    void train(){
        for(int epoch=0;epoch<=sweeps24;epoch++){
            collect(epoch==sweeps24?1900:720,epoch);
            if(epoch==sweeps24)break;
            policyEval(epoch==0?13:7);
            optimize(epoch);
        }
    }
};

