#include "splice30.cpp"
namespace Splice{
struct Critic{
    float A[F0][192],a[192],B[192][96],b[96],C[96][128],c[128];
    void eval(const signed char*x,float*out)const{
        float m[192],r[96],y[128];
        memcpy(m,a,sizeof a);memcpy(r,b,sizeof b);memcpy(y,c,sizeof c);
        for(int j=0;j<F0;j++)if(x[j]){
            float v=x[j]*(1.f/64.f);
            for(int k=0;k<192;k++)m[k]+=v*A[j][k];
        }
        for(int j=0;j<192;j++){
            float v=tanhf(m[j]);for(int k=0;k<96;k++)r[k]+=v*B[j][k];
        }
        for(int j=0;j<96;j++){
            float v=tanhf(r[j]);for(int k=0;k<128;k++)y[k]+=v*C[j][k];
        }
        for(int j=0;j<128;j++)out[j]+=y[j];
    }
};
struct Options{float margin,gap,mode,cooldown,until,opp,discount,confidence;};
struct Pilot{
    int last=-400,second=0,expect=-1,tries=0,accepted=0,changed=0;
    int act(const Session&ctx,Plan&p,const Options&cfg,const Choice&d,const Critic*models,int size){
        int t=p.turn,k=d.fav;
        if(second){
            int j=second;second=0;
            if(d.order[j]>=0&&t-last<=24&&(expect<0||k==expect)&&d.raw[k]-d.raw[d.order[j]]<9.f){
                accepted++;return d.order[j];
            }
        }
        if(!size||t-last<cfg.cooldown||t>=cfg.until||t<12||d.order[1]<0)return k;
        if(cfg.mode==3&&p.agent.tail<=1&&p.agent.empty<=21&&!p.agent.memo.blocked&&t<324)return k;
        float values[128]={};
        signed char x[F0];d.encode(x,all[0],ctx.me,t);
        for(int j=0;j<size;j++)models[j].eval(x,values);
        for(int i=0;i<128;i++)values[i]/=size;
        float best=cfg.margin;int action=0;
        auto score=[&](int u){return (.62f*values[u]+.38f*(values[9+u]+values[18+u]))/6.f;};
        for(int j=1;j<NUM;j++){
            int a=d.order[j/3];
            if(a<0||(cfg.mode==1&&j%3)||(cfg.mode==2&&j<3))continue;
            float penalty=cfg.gap*max(d.raw[k]-d.raw[a],0.f);
            float value=score(j)-score(0)-penalty;
            if(j%3){
                float c=score(j/3*3)+values[27+j]/6.f-score(0)-penalty;
                value+=cfg.discount*(c-value)-cfg.opp;
            }
            if(value>best){best=value;action=j;}
        }
        if(action==0)return k;
        last=t;
        if(action%3){
            int offset=54+24*(action/3);
            float*start=values+offset;
            int task=int(max_element(start,start+24)-start);
            float z=0.f;
            for(int j=0;j<24;j++)z+=expf(start[j]-start[task]);
            expect=cfg.confidence>=0?task:-1;
            if(1.f/z<cfg.confidence)return k;
            second=action%3;tries++;
        }
        if(action/3)changed++;
        return d.order[action/3];
    }
};
PUBLIC int splice_screen30(int jobs,const int*g,const Teacher*net,const int16_t*ids,const float*draws,
                   const int16_t*orig,int count,const Critic*models,const Options*options,int16_t*res,int16_t*trace){
    n=1;int mismatch=0;
    for(int s=0;s<jobs;s++){
        int i=ids[3*s],other=1-i,cut=ids[3*s+2];
        Session ctx{g,i,ids[3*s+1],draws+400*s,net,1.f};
        auto src=orig+s*400*24;
        int pos[2];pos[i]=src[0];pos[other]=src[1];
        reset24(pos);
        Plan p{};p.agent.initialize(all[0],i);
        int score=0,jams=0,late=0;
        Pilot actor;
        for(int t=0;t<400;t++){
            auto f=src+24*t;
            auto&z=all[0];
            if(t<=cut&&(f[0]!=z.pose[i]||f[1]!=z.pose[other]||f[2]!=z.hand[i]||f[3]!=z.hand[other]))return -1001-t;
            int a=f[6],task=-1;
            int b=peers[ctx.index].sample(z,t,1.f,other,ctx.u[t]);
            if(t<cut){mismatch+=b!=f[7];b=f[7];}
            else{
                a=p.task<0?-1:p.agent.action(z,i,t,p.task,t-p.begin);
                if(a<0){
                    Choice dec;dec.init(p,ctx);
                    task=actor.act(ctx,p,*options,dec,models,count);
                    a=assign_task(p,ctx,task);
                }
            }
            int cell=z.pose[i]/4,target=z.pose[other]/4;
            score+=p.update(ctx,a,b);
            if(a<4&&cell+offset[a]==target&&z.pose[i]/4==cell)jams++;
            late+=p.agent.empty>=26;
            if(trace){auto x=trace+6*(s*400+t);
                x[0]=a;x[1]=b;x[2]=score;x[3]=task;x[4]=actor.second;x[5]=actor.changed+actor.accepted;
            }
        }
        auto y=res+s*6;y[0]=score;y[1]=actor.changed;y[2]=actor.tries;y[3]=actor.accepted;y[4]=jams;y[5]=late;
    }
    return mismatch;
}
}

