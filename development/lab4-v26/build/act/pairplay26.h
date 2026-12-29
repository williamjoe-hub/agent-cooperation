// Counterfactual policy improvement. Fork the joint state before an option.
// The alternate continuation receives the very same per-tick teammate uniforms.
namespace pairs26 {
struct Stepper {
    PlayMem m;
    int tick=0,pick=-1;
    int go(World& z,int i,int t) {
        if(pick<0)return -1;
        return m.action(z,i,t,pick,t-tick);
    }
    int force(World& z,int i,int t,int a) {
        tick=t;pick=a;int u=go(z,i,t);return u<0?4:u;
    }
    int next(World& z,int i,int t,const Fn* net,float u,bool greedy) {
        int a=go(z,i,t);
        if(a>=0)return a;
        float x[NIN+32],h[NA];
        int n=m.features(z,i,t,x,h);assert(n<=NIN);
        fill(x+n,x+NIN,0.f);
        return force(z,i,t,net->choose(x,h,u,greedy));
    }
    float one(int i,int t,int a,int q,float noise,float temp,float &score) {
        World v=all[0];
        int j=1-i;
        B acts[2],log[2][NF];
        acts[i]=a;acts[j]=peers[q].sample(v,t,temp,j,noise);
        move24(acts,log[0]);
        m.note(v,all[0],i,a,t+1);
        if(m.interrupt(v,all[0],i,a,t+1-tick,pick))pick=-1;
        float order=log[0][5]+log[1][5];score+=order;
        return order-.0022f*log[i][8]-.0016f*log[j][8]-.0008f*log[i][7];
    }
};
float stock(const World& z,int end){
    if(end>=400)return 0;
    float rest=400-end,save=0.f;int need=0,active=0;
    for(int p=0;p<n_pots;p++){
        int h=z.stage[p];need+=max(0,h-20);active+=h<=20;
        if(h>20)save+=.169f*(23-h)*clamp((rest-21.f)/24.f,0.f,1.f);
        else save+=(.506f+.0102f*(20-h))*clamp((rest-h)/10.f,0.f,1.f);
    }
    int plate=0,crop=0,cooked=0;
    for(int c=0;c<length;c++){crop+=z.stock[c]==3;plate+=z.stock[c]==5;cooked+=z.stock[c]==9;}
    save+=min(need,crop)*.065f*clamp((rest-23.f)/30.f,0.f,1.f)+min(active,plate)*.042f+cooked*.69f;
    for(int r=0;r<2;r++){
        auto f=paths(z.pose[r]);int h=z.hand[r];
        if(h==9){int d=88;for(int j=0;j<npass;j++)d=min(d,int(f[pass[j]].d));save+=(d<=rest?.977f-.012f*min(16,d):.0f);}
        if(h==3&&need&&rest>22){
            int d=16;for(int l=0;l<n_pots;l++)if(z.stage[l]>20)d=min(d,int(f[design[l]].d));
            save+=.148f-.00625f*d;
        }
        if(h==5&&active)save+=.078f;
    }
    return save;
}
float simulate(Stepper w,int i,int t,int q,float temp,int a,const Fn* net,int horizon,float*noise,float*draw,bool greedy,float&orders){
    int end=min(400,t+horizon);float total=0.f,weight=1.f;orders=0;
    for(int j=t;j<end;j++){
        int u=j==t?w.force(all[0],i,j,a):w.next(all[0],i,j,net,draw[j],greedy);
        total+=weight*w.one(i,j,u,q,noise[j],temp,orders);
        weight*=.9952f;
    }
    return total+weight*stock(all[0],end);
}
}
PUBLIC int pair26(int seed,int batches,int horizon,int limit,float heat,float explore,const int* init,const int* partner,const float* temps,
            const Fn* net,float*obs,float*hints,float*tab,int*counts){
    using namespace pairs26;
    n=1;rg.seed(seed);int used=0;
    for(int j=0;j<batches;j++){
        reset24(init+2*j);
        int i=j%2,q=partner[j],start=used;
        Stepper w;w.m.initialize(all[0],i);
        float orders=0,noise[400],draw[400];
        for(int k=0;k<400;k++){noise[k]=rand25();draw[k]=rand25();}
        bool play=(rand25()<explore);
        int fork=rg()%10;
        for(int t=0;t<400;t++){
            int action=w.go(all[0],i,t);
            if(action<0){
                float x[NIN+32],h[NA];
                int d=w.m.features(all[0],i,t,x,h);if(d>NIN)return -d;
                fill(x+d,x+NIN,0.f);
                int a=net->choose(x,h,0.f,true);
                if(t>=fork&&t<399&&used-start<limit){
                    float act[NA],v[NA],p[NA];
                    float h0=h[a];h[a]=-1.e4f;
                    int b=net->choose(x,h,rand25(),false);
                    if(rand25()<heat){
                        int h1=b;float u=h[b];h[b]-=(rand25()*2.6f);
                        b=net->choose(x,h,rand25(),false);h[h1]=u;
                    }
                    h[a]=h0;
                    if(b!=a&&h[b]>-40.f){
                        World before=all[0];int span=max(15,horizon+int(rg()%33)-16);
                        bool deterministic=rand25()>.235f;
                        float r,s;
                        float v0=simulate(w,i,t,q,temps[j],a,net,span,noise,draw,deterministic,r);
                        all[0]=before;
                        float v1=simulate(w,i,t,q,temps[j],b,net,span,noise,draw,deterministic,s);
                        all[0]=before;
                        memcpy(obs+used*NIN,x,sizeof(float)*NIN);memcpy(hints+used*NA,h,sizeof h);
                        float *row=tab+8*used;
                        row[0]=a;row[1]=b;row[2]=v0-v1;row[3]=r-s;row[4]=t;row[5]=q;row[6]=v0;row[7]=v1;
                        used++;
                        fork=t+max(3,310/limit+(int)(rg()%9)-4);
                    }else fork=t+1;
                }
                int real=play?net->choose(x,h,draw[t],false):a;
                action=w.force(all[0],i,t,real);
            }
            w.one(i,t,action,q,noise[t],temps[j],orders);
        }
        counts[j]=int(orders);
    }
    return used;
}

