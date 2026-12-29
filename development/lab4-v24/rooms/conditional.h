// Correct one-step mixture bias. A teammate sampled at episode start
// keeps the same behavior parameters after a turn or a delivery.
struct Conditional {
    using Response=array<float,6>;
    vector<Response> v,next,offset;
    vector<int> selected;
    vector<int> active;
    vector<float> reference;
    Conditional():v(graph.size()),next(graph.size()),offset(graph.size()),selected(graph.size(),-1),reference(graph.size()){
        for(int i=1;i<graph.size();i++){
            reference[i]=graph[i].v;
            if(graph[i].visits||graph[i].demo>=4)active.push_back(i);
        }
        cout<<" persistent teammate support "<<active.size()<<endl;
    }
    inline Response path(int i,const Linkage&e,bool baseline){
        auto child=e.next;
        Response result={};
        for(int j=0;j<nmember;j++){
            const uint8_t*p=hidden[i].p[j];float q=0,sum=0;
            for(int b=0;b<6;b++){
                int id=child[b]&MASK;q+=p[b]*v[id][j];sum+=p[b];
            }
            result[j]=discount*q/sum;
        }
        return result;
    }
    inline Response correction(int i,const Linkage&e,const State&z){
        auto child=e.next;float value[6];float common=0;
        for(int b=0;b<6;b++){
            State y=z;int reward=flow::advance(y,e.next[0]>>24,b);
            int id=child[b]&MASK;value[b]=reward+discount*(id?reference[id]:potential(y)-penalty);
            common+=graph[i].p[b]*value[b];
        }
        Response out={};
        for(int j=0;j<nmember;j++){
            const uint8_t*p=hidden[i].p[j];float q=0,sum=0;
            for(int b=0;b<6;b++)q+=p[b]*value[b],sum+=p[b];
            out[j]=q/sum-common;
        }
        return out;
    }
    void estimate(int ticks){
        for(int i:active){
            int a=graph[i].act;
            if(a<0)continue;
            State z=decode(graph[i].key);
            for(int j=heads[i];j<heads[i+1];j++){
                if(int(edges[j].next[0]>>24)!=a)continue;
                selected[i]=j;offset[i]=correction(i,edges[j],z);
                break;
            }
            v[i]={};
        }
        for(int t=0;t<ticks;t++){
            for(int i:active){
                if(selected[i]<0)continue;
                Response row=path(i,edges[selected[i]],false);
                for(int j=0;j<nmember;j++)next[i][j]=offset[i][j]+.976f*row[j];
            }
            v.swap(next);
        }
    }
    int improve(int ticks,float fraction,float margin){
        estimate(ticks);int count=0;
        for(int i:active){
            if(selected[i]<0)continue;
            auto&node=graph[i];auto&latent=hidden[i];
            State z=decode(node.key);int actor=node.act;
            float hi=-100,base=-100;int winner=-1;
            int total=accumulate(latent.seen,latent.seen+nmember,0);
            Response mass={};
            for(int j=0;j<nmember;j++)mass[j]=.15f/nmember+.85f*(latent.seen[j]+9.f/nmember)/(total+9.f);
            for(int h=heads[i];h<heads[i+1];h++){
                auto &link=edges[h];int a=link.next[0]>>24;
                auto d=correction(i,link,z),future=path(i,link,false);
                float q=link.bias+discount*eval(node.p,reference,link);
                float cover=0;for(int b=0;b<6;b++)if((link.next[b]&MASK)>0)cover+=node.p[b];
                if(cover<.65f&&a!=actor)continue;
                float residual=0;
                for(int j=0;j<nmember;j++)residual+=mass[j]*(d[j]+.976f*future[j]);
                q+=fraction*residual;
                if(q>hi)hi=q,winner=a;
                if(a==actor)base=q;
            }
            if(winner>=0&&winner!=actor&&hi-base>=margin)node.act=winner,count++;
        }
        cout<<" conditional policy changes "<<count<<" mix "<<fraction<<" threshold "<<margin<<endl;
        return count;
    }
};
void persistent(int passes){
    connect(false);
    {
        Conditional branch;
        for(int j=0;j<passes;j++){
            branch.improve(39,.90f,.0025f);
            rollout(7900,5+j);
        }
    }
    clearEdges();
}
