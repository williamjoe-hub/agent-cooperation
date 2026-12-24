// Shared random streams for a pair of choices at an uncertain decision.
// Both futures continue the current policy and the same partner. The actor
// never receives the simulator's choice of peer, or any unrevealed action.
float gammaR=.994f,lambda=.945f;
long long branchSteps=0,comparisons=0;
float reward17(const State&old,const State&cur,int d,const Memory&h,int t){
    float r=d+(t<399?gammaR*shapeValue(cur):0)-shapeValue(old);
    if(h.clash>1)r-=.008f;
    if(h.stall>=6&&h.freeze>=11&&cur.h[0]!=5)r-=.006f;
    return r;
}
float simulate17(State z,Memory h,Population &other,int t,int a){
    float q=0,disc=1;
    int last=min(400,t+15);
    Row row;Trace tr;
    for(int u=t;u<=last&&u<400;u++){
        if(u>t){
            row.build(z,h,u);float tail=tr.compute(row);
            if(u==last)return q+disc*tail;
            a=tr.sample(false);
        }
        State old=z;
        int b=other.act(z,u),d=dyn(z,a,b);
        h.update(old,z,a);
        q+=disc*reward17(old,z,d,h,u);
        disc*=gammaR;
        branchSteps++;
    }
    return q;
}
int episode(Row*rows,bool arg,int selected=-1){
    auto start=starts[gen()%starts.size()];ownRole=gen()%2;
    State z{0,{(uint16_t)start.first,(uint16_t)start.second},{1,1},{23,23}};
    Population other;other.start(selected);
    int meals=0;
    Memory history;
    int next=gen()%12;
    for(int t=0;t<400;t++){
        Row&r=rows[t];r.build(z,history,t);
        Trace tr;
        r.V=tr.compute(r);
        int a=tr.sample(arg);
        r.move=a;r.prob=tr.soft[a];r.extra=0;r.alt=a;
        if(!arg&&t>=next){
            int alt=-1;float score=-1.f;
            for(int j=0;j<6;j++)if(j!=a&&tr.soft[j]>score&&r.base[j]>-50){score=tr.soft[j];alt=j;}
            if(alt>=0&&(score>.048f||history.stall>4||history.clash>0||history.freeze>=15)){
                auto startGen=gen;
                float primary=simulate17(z,history,other,t,a);
                gen=startGen;
                float alternative=simulate17(z,history,other,t,alt);
                gen=startGen;
                r.alt=alt;
                r.extra=max(-1.8f,min(1.8f,7.f*(primary-alternative)));
                next=t+18;
                comparisons++;
            }else next=t+2;
        }
        int b=other.act(z,t);
        r.partner=b;
        State old=z;int orders=dyn(z,a,b);
        meals+=orders;
        history.update(old,z,a);
        r.R=reward17(old,z,orders,history,t);
        r.transfer=(old.h[1]!=z.h[1]);r.blocked=history.clash>0;
    }
    float prev=0,adv=0;int event=999,clash=999;
    for(int t=399;t>=0;t--){
        Row&r=rows[t];
        if(r.transfer)event=t;
        if(r.blocked)clash=t;
        r.transfer=event-t<5;r.blocked=clash-t<4;
        r.A=adv=r.R+gammaR*(prev+lambda*adv)-r.V;r.R=r.V+r.A;prev=r.V;
    }
    return meals;
}

