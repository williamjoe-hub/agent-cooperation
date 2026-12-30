// Simulate timed production plans with shared partner noise and the same post-prefix controller.
#include "turnout30.cpp"
namespace Local30 {
struct Route {
    int at=-1, task=-1, step=0, stock=0, served=0, original=0;
    bool done=false;
    int run(const Session&ctx,Plan&plan,int base,const int*cfg){
        int i=ctx.me;auto &z=all[0];auto g=ctx.g;
        int self=z.pose[i],peer=z.pose[i^1],hand=z.hand[i],mate=z.hand[i^1];
        int turn=plan.turn,cell=self/4,x=cell%9,y=cell/9;
        int p=32,o=9; // The central stove and source on the public kitchen.
        int count=(z.stock[21]==3)+(z.stock[30]==3)+(z.stock[12]==3);
        int left=max(0,z.stage[pot[p]]-20);
        int xa=peer/4%9,ya=peer/4/9;
        bool leftside=x<=2,inside=x==4&&y<5;
        int cap=cfg[1],constraint=cfg[2],stage=cfg[3],cut=cfg[4],depth=cfg[5],sides=cfg[6];
        if(done||turn<cfg[0]||turn>=cut||hand==5||hand==9)return base;
        if(at<0){
            if(!leftside&&turn>=cfg[0]+depth){done=true;return base;}
            if(!leftside)return base;
            if(sides==1&&xa<4&&mate==3)return base;
            if(sides==2&&mate==3)return base;
            if(sides==3&&xa<=2)return base;
            if(sides==4&&(!left||mate==3))return base;
            if(!left||count>=2||!cap)return base;
            at=turn;stock=count;original=left;
        }
        if(turn-at>=34||plan.agent.memo.blocked>=3){done=true;return base;}
        if(inside&&hand==1&&left==0){done=true;return base;}
        if(task<0){
            int want=cap;
            if(constraint==1)want=min(want,left-1);
            if(constraint==2)want=min(want,left-1-(mate==3));
            if(constraint==3)want=min(want,max(0,original-1));
            if(constraint==4)want=min(want,2-(mate==3));
            if(hand==1){
                if(!leftside||(!count&&!left)){done=true;return base;}
                task=o;
            }else if(hand==3&&leftside&&count<want){
                int first=stage==1?21:stage==2?12:30;
                if(z.stock[first])first=stage==1?30:21;
                if(z.stock[first]){done=true;return base;}
                task=first;
            }else{
                done=true;
                if(!count||constraint!=5)return base;
                task=p;
            }
        }
        int l=pier::walk(g,self,task),a=pier::first(l);
        if(a==5){
            if(task==p&&!left)return base;
            task=-1;
        }
        if(a<4&&pier::go(g,self,a)/4==peer/4){
            int other=pier::walk(g,self,task,peer/4);
            if((other&127)<(l&127)+4)a=pier::first(other);
            else if(plan.agent.memo.blocked>=1)return base;
        }
        return a;
    }
};
PUBLIC int larder30(int cases,int opts,const int*g,const Teacher*net,const int16_t*hist,const int16_t*index,
            const float*draws,const int*controls,int16_t*out){
    n=1;
    for(int h=0;h<cases;h++){
        int i=index[h*3],id=index[h*3+1],start=index[h*3+2];const int16_t*tr=hist+24*400*h;
        int pos[2];pos[i]=tr[0];pos[1-i]=tr[1];
        Session ctx{g,i,id,draws+400*h,net,1.f};
        Plan initial{};reset24(pos);initial.agent.initialize(all[0],i);int prior=0;
        for(int t=0;t<start;t++){
            auto*f=tr+24*t;auto&z=all[0];
            if(z.pose[i]!=f[0]||z.pose[i^1]!=f[1]||z.hand[i]!=f[2]||z.hand[i^1]!=f[3])return -1-h;
            prior+=initial.update(ctx,f[6],f[7],true);
        }
        World seed=all[0];
        for(int q=0;q<opts;q++){
            auto*cfg=controls+7*q;
            Plan plan=initial;all[0]=seed;
            Route strategy;int score=prior,diff=0,first=-1;float shaped=0;
            for(int t=start;t<400;t++){
                int a=plan.steer(ctx);
                int b=strategy.run(ctx,plan,a,cfg);
                if(a!=b){diff++;if(first<0)first=t;}
                score+=plan.update(ctx,b,-1,a!=b);
                if(t==94||t==158||t==270)shaped+=score+amount(all[0]);
                if(q>0&&t>=cfg[4]&&diff==0)break;
            }
            auto target=out+5*(opts*h+q);
            if(q>0&&diff==0){std::copy(out+5*opts*h,out+5*opts*h+5,target);continue;}
            target[0]=score;target[1]=int(shaped*32);target[2]=diff;target[3]=first;target[4]=strategy.at;
        }
    }
    return 0;
}
}

