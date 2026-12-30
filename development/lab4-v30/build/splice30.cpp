// Two-decision policy improvement. For every decision try several complete
// continuations, including an immediate change and its complementary follow-up.
// Future draws, partner identities and private state are targets only.
#include "market30.cpp"
namespace Splice {
using namespace Exchange;
constexpr int F0=1664, BR=3, NUM=9, FEATURES=8, Y0=8+NUM*FEATURES;
struct Choice:Decision{
    int order[BR];
    int init(Plan&p,const Session&ctx){
        examine(p,ctx,all[0]);order[0]=fav;
        int m=mask&~(1<<fav);
        for(int k=1;k<BR;k++){
            int id=-1;
            for(int a=0;a<countA;a++)if((m>>a&1)&&(id<0||raw[a]>raw[id]))id=a;
            order[k]=id;
            if(id>=0)m&=~(1<<id);
        }
        return fav;
    }
    void encode(signed char*dest,const World&z,int me,int t)const{
        auto quantize=[](float a){return (signed char)clamp(int(lrintf(a*64.f)),-127,127);};
        for(int k=0;k<DIM;k++)dest[k]=quantize(x[k]);
        fill(dest+DIM,dest+F0,0);
        for(int i=0;i<3;i++){
            int a=order[i];if(a<0)continue;
            int b=1344+32*i;
            dest[b+a]=64;
            float delta=raw[fav]-raw[a];
            dest[b+24]=quantize(delta*.08f);
            dest[b+25]=quantize(delta*.3f);
            for(int j=0;j<6;j++)dest[b+26+j]=delta<(1<<j)*.5f?64:0;
        }
        for(int k=0;k<2;k++){
            int j=k^me;
            dest[1440+81*k+z.pose[j]/4]=64;
            dest[1602+24*k+z.stage[k]]=64;
            dest[1650+4*k+min(3,z.hand[j]>>1)]=64;
        }
        dest[1658+me]=64;
        for(int j=0;j<4;j++)dest[1660+j]=(400-t)<=(j+1)*25?64:0;
    }
};
struct Snapshot{World world;Plan plan;Choice opt;};
static Snapshot forks[400];
struct Trace{
    float weighted=0,late=0,early=0,weight=0,lag=0;
    int score=0,jams=0;
    void update(const Session&ctx,Plan&p,int a,int start,int length){
        int i=ctx.me,s=all[0].pose[i],q=all[0].pose[1-i];
        score+=p.update(ctx,a);
        int dt=p.turn-start;
        if(a<4&&s/4+offset[a]==q/4&&all[0].pose[i]/4==s/4)jams++;
        float val=score+stockvalue(all[0]);
        float w=min(.98f,.15f+1.6f*dt/length);
        weighted+=w*val;weight+=w;
        late=val;
        if(dt<=28)early=val;
        lag+=p.agent.empty>=25;
    }
    void export_y(float*y,int task,int elapsed)const{
        y[0]=weighted/max(.01f,weight);y[1]=late;y[2]=early;y[3]=float(score);
        y[4]=jams;y[5]=lag;y[6]=task;y[7]=elapsed;
    }
};
static long long frames;
void tree(const Session&ctx,Snapshot&root,int horizon,float*y){
    int start=root.plan.turn,end=min(400,start+horizon),span=end-start;
    fill(y,y+NUM*FEATURES,-99.f);
    for(int first=0;first<BR;first++){
        int task=root.opt.order[first];if(task<0)break;
        Plan p=root.plan;all[0]=root.world;Trace counter;
        int a=assign_task(p,ctx,task);
        counter.update(ctx,p,a,start,span);
        Choice next;
        while(p.turn<end){
            int u=p.task<0?-1:p.agent.action(all[0],ctx.me,p.turn,p.task,p.turn-p.begin);
            if(u<0){next.init(p,ctx);break;}
            counter.update(ctx,p,u,start,span);
        }
        int delay=p.turn-start;
        frames+=delay;
        float *row=y+first*BR*FEATURES;
        if(p.turn==end){counter.export_y(row,-1,delay);continue;}
        auto base=all[0];
        for(int second=0;second<BR;second++){
            int follow=next.order[second];if(follow<0)break;
            Plan continuation=p;
            all[0]=base;
            Trace r=counter;
            r.update(ctx,continuation,assign_task(continuation,ctx,follow),start,span);
            while(continuation.turn<end){
                int v=continuation.steer(ctx);
                r.update(ctx,continuation,v,start,span);
            }
            frames+=span-delay;
            r.export_y(row+second*FEATURES,follow,delay);
        }
    }
}
int episode(const Session&ctx,const int*pos,int sample,int k,int horizon,float variation,signed char*out,float*labels){
    Plan p{};int i=ctx.me;
    reset24(pos);p.agent.initialize(all[0],i);
    int score=0,nopen=0,when[400];
    for(int t=0;t<400;t++){
        int a=p.task<0?-1:p.agent.action(all[0],i,t,p.task,t-p.begin);
        if(a<0){
            auto&r=forks[t];
            int primary=r.opt.init(p,ctx);
            if(t>=8&&t<396&&r.opt.order[1]>=0){
                r.plan=p;r.world=all[0];when[nopen++]=t;
                if(rand25()<variation){
                    int j=r.opt.order[1+(r.opt.order[2]>=0&&rg()%4==0)];
                    if(r.opt.raw[primary]-r.opt.raw[j]<10.f)primary=j;
                }
            }
            a=assign_task(p,ctx,primary);
        }
        score+=p.update(ctx,a);
    }
    frames+=400;
    if(!nopen)return -200;
    for(int x=0;x<min(nopen,k);x++)swap(when[x],when[x+rg()%(nopen-x)]);
    for(int x=0;x<k;x++){
        int t=when[x%nopen];auto&r=forks[t];auto y=labels+x*Y0;
        r.opt.encode(out+x*F0,r.world,i,t);
        y[0]=sample;y[1]=t;y[2]=r.opt.fav;y[3]=score;y[4]=i;y[5]=ctx.index;y[6]=nopen;y[7]=variation;
        tree(ctx,r,horizon,y+8);
    }
    return score;
}
PUBLIC int sample_splice30(int seed,int jobs,int k,int horizon,const int*g,const Teacher*teacher,const int*pos,
    const int*peers0,const float*draws,const float*temps,const float*vary,signed char*x,float*y,long long*steps){
    n=1;rg.seed(seed);frames=0;
    int total=0;
    for(int j=0;j<jobs;j++){
        Session ctx{g,j%2,peers0[j],draws+400*j,teacher,temps[j]};
        int score=episode(ctx,pos+2*j,j,k,horizon,vary[j],x+F0*k*j,y+Y0*k*j);
        if(score<0)return score;
        total+=score;
    }
    *steps=frames;return total;
}
}

