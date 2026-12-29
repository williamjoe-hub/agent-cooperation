// Offline paired interventions. Identical future peer uniforms, different visible world.
#include <algorithm>
struct Reach26{
    Canto mem;
    int tick=-1,task=-1;
    float utility=0,orders=0;
    int choose(int i,int t,const Fn&policy,float*x,float*h){
        int d=mem.features(all[0],i,t,x,h);assert(d<=NIN);
        fill(x+d,x+NIN,0.f);
        int u=policy.choose(x,h,0.f,true);
#ifdef ROOM26
        if ((mem.tail>=3&&mem.tail%4==3)||(mem.empty>=28&&mem.empty%5==3)||(mem.memo.blocked>=7&&t%5==0)){
            float old=h[u];h[u]=-500.f;int a=policy.choose(x,h,0.f,true);h[u]=old;
            if(h[a]>-40.f)u=a;
        }
#endif
        return u;
    }
    int next(int i,int t){
        if(task<0)return -1;
        return mem.action(all[0],i,t,task,t-tick);
    }
    void advance(int i,int t,int a,int b){
        World z=all[0];
        B act[2],events[2][NF];act[i]=a;act[i^1]=b;
        move24(act,events[0]);mem.note(z,all[0],i,a,t+1);
        for(int j=0;j<2;j++){
            orders+=events[j][5];
            utility+=events[j][5]-.0008f*events[j][8];
        }
        if(task>=0&&mem.interrupt(z,all[0],i,a,t-tick,task))task=-1;
    }
    int assign(int i,int t,int opt){
        task=opt;tick=t;
        int a=next(i,t);return a<0?4:a;
    }
};
static float value_of_stock26(const World&z,int stop){
    if(stop>=400)return 0;
    int left=400-stop;float v=0;
    for(int p=0;p<n_pots;p++){
        int h=z.stage[p];
        if(h>20)v+=.165f*(23-h)*min(1.f,max(0.f,(left-21)*.037f));
        else v+=(.493f+.0091f*(20-h))*min(1.f,max(0.f,(left-h)*.092f));
    }
    int want=0,busy=0;
    for(int p=0;p<n_pots;p++)want+=max(0,z.stage[p]-20),busy+=z.stage[p]<=20;
    for(int j=0;j<2;j++){
        int h=z.hand[j];auto path=paths(z.pose[j]);
        if(h==9){
            int d=path[near25(z.pose[j],pass,npass)].d;
            if(left>=d)v+=.985f-.011f*min(22,d);
        }
        if(h==3&&want&&left>27){
            int d=32;
            for(int l=0;l<n_pots;l++)if(z.stage[l]>20)d=min(d,int(path[design[l]].d));
            v+=max(0.f,.16f-.009f*d);
        }
        if(h==5&&busy&&left>7)v+=.053f;
    }
    int items=0,good=0;
    for(int c=0;c<length;c++){
        if(z.stock[c]==9)good++;
        if(z.stock[c]==3)items++;
    }
    return v+(left>8?.72f:0.f)*good+(left>29?.048f:0.f)*min(want,items);
}
static float fork26(Reach26 sim,int i,int t,int task,int len,int k,float temp,const float*u,const Fn&policy,float&orders){
    int end=min(t+len,400);
    float x[NIN+8],h[NA];sim.utility=sim.orders=0;
    for(int r=t;r<end;r++){
        int a=r==t?sim.assign(i,r,task):sim.next(i,r);
        if(a<0)a=sim.assign(i,r,sim.choose(i,r,policy,x,h));
        int b=peers[k].sample(all[0],r,temp,i^1,u[r-t]);sim.advance(i,r,a,b);
    }
    orders=sim.orders;
    return sim.utility+value_of_stock26(all[0],end);
}
// Input per game: role, partner, replay steps, trace #, teacher, number of samples.
PUBLIC int paired26(int seed,int batch,const int*ids,const int16_t*tr,const Fn*policies,const float*temp,int horizon,int reps,int cap,float*obs,float*prior,float*records,int*meta){
    int total=0;n=1;rg.seed(seed);
    if(horizon>160||reps>8)return -3;
    for(int ep=0;ep<batch;ep++){
        const int*row=ids+ep*6;
        int i=row[0],q=row[1],pre=row[2],file=row[3],kind=row[4],per=row[5];
        const auto orig=tr+24*400*file;int v[2];v[i]=orig[0];v[i^1]=orig[1];
        reset24(v);Reach26 m{};m.mem.initialize(all[0],i);
        const Fn&policy=policies[kind];
        int used=0;
        for(int t=0;t<pre;t++){
            auto step=orig+t*24;
            if(all[0].pose[i]!=step[0]||all[0].pose[i^1]!=step[1]||all[0].hand[i]!=step[2]||all[0].hand[i^1]!=step[3])return -4;
            m.advance(i,t,step[6],step[7]);
        }
        int when=pre+rg()%14;
        for(int t=pre;t<397&&used<per;t++){
            int a=m.next(i,t);
            if(a<0){
                float x[NIN+8],h[NA];
                int focus=m.choose(i,t,policy,x,h);
                if(t>=when){
                    int alts[NA],num=1;alts[0]=focus;float rank[NA];
                    bool busy=m.mem.empty>22||m.mem.memo.jam||m.mem.memo.blocked||m.mem.memo.hold[1]>19;
                    for(int k=0;k<NA;k++){
                        if(k==focus||h[k]<-40)continue;
                        int call=m.mem.action(all[0],i,t,k,0);if(call<0)continue;
                        if(k>=13&&!busy&&rand25()>.24f)continue;
                        rank[k]=.32f*h[k]+rand25()*3.f+(k<12?.35f:0.f);
                        alts[num++]=k;
                    }
                    sort(alts+1,alts+num,[&](int a,int b){return rank[a]>rank[b];});
                    num=min(num,cap);
                    if(num>1){
                        World z=all[0];
                        float u[8][160];
                        int length26=horizon-10+int(rg()%21);
                        for(int r=0;r<reps;r++)for(int j=0;j<length26;j++)u[r][j]=rand25();
                        float*y=records+total*NA*3;fill(y,y+3*NA,-200.f);
                        for(int l=0;l<num;l++){
                            int k=alts[l];float sum=0,ss=0,mass=0;
                            for(int r=0;r<reps;r++){
                                all[0]=z;float orders=0;
                                float score=fork26(m,i,t,k,length26,q,temp[ep],u[r],policy,orders);
                                sum+=score;ss+=score*score;mass+=orders;
                            }
                            y[k]=sum/reps;y[NA+k]=ss/reps-sum*sum/(reps*reps);y[2*NA+k]=mass/reps;
                        }
                        all[0]=z;
                        copy(x,x+NIN,obs+total*NIN);copy(h,h+NA,prior+total*NA);
                        int*r=meta+8*total;r[0]=i;r[1]=q;r[2]=t;r[3]=file;r[4]=kind;r[5]=focus;r[6]=busy;r[7]=length26;
                        if(rand25()<.085f)focus=alts[1+rg()%(num-1)];
                        total++;used++;when=t+6+rg()%14;
                    }
                }
                a=m.assign(i,t,focus);
            }
            int b=peers[q].sample(all[0],t,temp[ep],i^1,rand25());m.advance(i,t,a,b);
        }
    }
    return total;
}
