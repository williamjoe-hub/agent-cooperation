// Evolution of a frozen controller with coupled partner randomness. Trajectories
// are evaluated once until their first differing task; each descendant carries
// its own full copy of the current simulation and individual controller memory.
#include "turnout30.cpp"
namespace Local30 {
constexpr int S=64,J=48+countA;
struct EpisodePath {
    Plan plan;
    World world;
    int delivered,hits,still;
    double area;
    int ids[S],size;
    void init(int total,const Session&ctx,const int*position){
        plan=Plan{};
        reset24(position);
        plan.agent.initialize(all[0],ctx.me);world=all[0];
        size=total;delivered=hits=still=0;area=0;
        for(int u=0;u<size;u++)ids[u]=u;
    }
    void update(const Session&ctx,int act,int peer=-1,bool reset=false){
        World x=all[0];
        int got=plan.update(ctx,act,peer,reset);
        delivered+=got;
        world=all[0];
        if(world.pose[ctx.me]/4!=adj[x.pose[ctx.me]][act]/4)hits++;
        if(x.pose[ctx.me]==world.pose[ctx.me]&&x.hand[ctx.me]==world.hand[ctx.me])still++;
        area+=delivered;
    }
    void split(const Session&ctx,const float*params,int*groups){
        const Teacher&net=*ctx.net;
        float input[countX+16],h[countA],m[80],u[48],v[countA];
        int t=plan.turn;
        int d=plan.agent.features(all[0],ctx.me,t,input,h);
        if(d<countX)fill(input+d,input+countX,0.f);
        memcpy(m,net.a,sizeof m);memcpy(u,net.b,sizeof u);
        for(int j=0;j<countX;j++)if(input[j])for(int k=0;k<80;k++)m[k]+=input[j]*net.A[j][k];
        for(int j=0;j<80;j++){float f=tanhf(m[j]);for(int k=0;k<48;k++)u[k]+=f*net.B[j][k];}
        int shakeNow=shake&&((plan.agent.tail>=3&&plan.agent.tail%4==3)||(plan.agent.empty>=28&&plan.agent.empty%5==3)||(plan.agent.memo.blocked>=7&&t%5==0));
        for(int a=0;a<size;a++){
            int idx=ids[a];const float*theta=params+J*idx;
            for(int k=0;k<countA;k++)v[k]=net.c[k]+theta[48+k];
            for(int j=0;j<48;j++){
                float f=tanhf(u[j]+theta[j]);
                for(int k=0;k<countA;k++)v[k]+=f*net.C[j][k];
            }
            int best=-1;float peak=-1.e10f;
            for(int k=0;k<countA;k++){v[k]+=h[k];if(v[k]>peak)peak=v[k],best=k;}
            if(shakeNow){
                v[best]-=100.f;int other=0;
                for(int k=1;k<countA;k++)if(v[k]>v[other])other=k;
                if(h[other]>-40.f)best=other;
            }
            groups[a]=best;
        }
    }
};
static EpisodePath pool[S];
inline int eval(const Session&ctx,int count,int phase,int stop,const int*position,const float*theta,const int16_t*replay,float*out){
    auto&base=pool[0];base.init(count,ctx,position);
    for(int t=0;t<phase;t++){
        if(replay){const auto*x=replay+24*t;
            if(all[0].pose[ctx.me]!=x[0]||all[0].pose[1-ctx.me]!=x[1]||all[0].hand[ctx.me]!=x[2]||all[0].hand[1-ctx.me]!=x[3])return -1;
            base.update(ctx,x[6],x[7],true);
        }else{int a=base.plan.steer(ctx);base.update(ctx,a);}
    }
    base.plan.task=-1;
    int open=1,steps=0;
    while(open){
        EpisodePath branch=pool[--open];
        auto &plan=branch.plan;
        all[0]=branch.world;
        while(plan.turn<stop){
            steps++;
            int a=plan.task<0?-1:plan.agent.action(all[0],ctx.me,plan.turn,plan.task,plan.turn-plan.begin);
            if(a>=0){branch.update(ctx,a);continue;}
            int group[S],freq[countA]={},order[countA];
            branch.split(ctx,theta,group);
            int nopt=0;
            for(int j=0;j<branch.size;j++)if(!freq[group[j]]++)order[nopt++]=group[j];
            for(int q=nopt-1;q>=0;q--){
                int key=order[q];
                EpisodePath *u=&branch;
                if(q){if(open>=S)return -2;u=&pool[open++];*u=branch;}
                if(nopt>1){
                    int k=0;
                    for(int j=0;j<branch.size;j++)if(group[j]==key)u->ids[k++]=branch.ids[j];
                    u->size=k;
                }
                all[0]=u->world;
                u->plan.task=key;u->plan.begin=plan.turn;
                a=u->plan.agent.action(all[0],ctx.me,plan.turn,key,0);
                u->update(ctx,a<0?4:a);
            }
        }
        for(int j=0;j<branch.size;j++){
            auto p=out+branch.ids[j]*5;
            p[0]=branch.delivered;p[1]=branch.area/stop;
            p[2]=amount(branch.world);p[3]=branch.hits;p[4]=branch.still;
        }
    }
    return steps;
}
PUBLIC int evolve30(int num,int count,int stop,const int*g,const Teacher*net,const int16_t*history,const int*index,const float*draws,const float*temps,const float*theta,float*out){
    if(count>S||stop>400||stop<1)return -3;
    n=1;int work=0;
    for(int h=0;h<num;h++){
        const int*ids=index+h*5;int i=ids[0],pos[2];pos[i]=ids[3];pos[1-i]=ids[4];
        Session ctx{g,i,ids[1],draws+400*h,net,temps[h]};
        int w=eval(ctx,count,ids[2],stop,pos,theta,history?history+24*400*h:nullptr,out+5*count*h);
        if(w<0)return w;
        work+=w;
    }
    return work;
}
}

