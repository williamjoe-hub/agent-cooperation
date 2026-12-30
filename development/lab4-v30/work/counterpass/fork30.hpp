// Training use only. Current-episode features never include peer actions or labels.
#include "cove30.hpp"
constexpr int D30=224,Q30=40,R30=20;
struct Residual30 {
    float A[D30][Q30],a[Q30],B[Q30][R30],b[R30],C[R30],bias;
    float predict(const float*x)const{
        float u[Q30],v[R30];memcpy(u,a,sizeof u);memcpy(v,b,sizeof v);
        for(int j=0;j<D30;j++)if(x[j])for(int k=0;k<Q30;k++)u[k]+=x[j]*A[j][k];
        for(int j=0;j<Q30;j++){
            float y=tanhf(u[j]);for(int k=0;k<R30;k++)v[k]+=y*B[j][k];
        }
        float s=bias;
        for(int j=0;j<R30;j++)s+=tanhf(v[j])*C[j];
        return s;
    }
};
static void logit30(const Net29&net,const float*x,const float*h,float*y){
    float u[80],v[48];memcpy(u,net.a,sizeof u);memcpy(v,net.b,sizeof v);
    memcpy(y,net.c,sizeof(float)*(NA+1));
    for(int j=0;j<NX29;j++)if(x[j])for(int k=0;k<80;k++)u[k]+=x[j]*net.A[j][k];
    for(int j=0;j<80;j++){float z=tanhf(u[j]);for(int k=0;k<48;k++)v[k]+=z*net.B[j][k];}
    for(int j=0;j<48;j++){float z=tanhf(v[j]);for(int k=0;k<=NA;k++)y[k]+=z*net.C[j][k];}
    for(int j=0;j<NA;j++)y[j]+=h[j];
}
static int primary30(const float*y){
    int q=0;for(int a=1;a<NA;a++)if(y[a]>y[q])q=a;return q;
}
static int secondary30(Cove30&m,const World&z,int i,int t,const float*h,const float*y,int q){
    int a=m.action(z,i,t,q,0),r=-1;float hi=-1.e6f;
    for(int u=0;u<NA;u++)if(u!=q&&h[u]>-40.f&&y[u]>hi&&y[q]-y[u]<=8.f){
        int b=m.action(z,i,t,u,0);if(b==a||b<0)continue;
        r=u;hi=y[u];
    }
    return r;
}
static void embed30(Cove30&m,const World&z,int i,int t,const float*x,const float*h,const float*y,int q,int r,float*f){
    int n=0;auto add=[&](float a){f[n++]=a;};
    add(i);add(t*.0025f);add(m.side);add(min(1.f,(400-t)*.025f));
    auto put=[&](int a,int b){for(int k=a;k<b;k++)add(x[k]);};
    put(0,8);put(14,18);put(24,64);put(230,244);put(258,264);put(278,281);put(416,432);
    add((y[q]-y[r])*.20f);
    auto src=paths(z.pose[i]),dst=paths(z.pose[1-i]);
    for(int u:{q,r}){
        int a=m.action(z,i,t,u,0);
        for(int j=0;j<12;j++)add(u==j);for(int j=0;j<6;j++)add(a==j);
        add(y[u]*.12f);add(h[u]*.14f);
        int c=u==11?-1:u<8?m.target[u]:home[m.side][m.side||u==10?u-8:m.potorder[u-8]];
        add(c<0?0:src[c].d*.1f);
        add(c<0?0:min(14,int(dst[c].d))*.1f);
        add(c>=0&&c==m.lastpoint);add(c>=0&&src[c].d<=1&&dst[c].d<=1);
        add(c>=0&&u<8&&bool(z.stock[c])!=(z.hand[i]==1));
        if(u<7){put(64+u*23,64+(u+1)*23);put(304+u*16,304+(u+1)*16);}
        else{for(int j=0;j<39;j++)add(0);}
    }
    assert(n==D30);
}
static float potential30(const World&z,int i,int side){
    int s=i^side;
    float v=0;
    for(int u=0;u<2;u++)v+=z.stage[u]>20?.187f*(23-z.stage[u]):.578f+.008f*(20-z.stage[u]);
    int load=z.hand[s],send=z.hand[1-s],vegetables=0,plates=0,hot=min(z.stage[0],z.stage[1]);
    for(int r=0;r<rows;r++){
        vegetables+=z.stock[shelf[r]]==3;
        plates+=z.stock[shelf[r]]==5;
    }
    if(load==9)v+=.955f-.004f*paths(z.pose[s])[pass[0]].d;
    else if(load==3&&max(z.stage[0],z.stage[1])>20)v+=.119f;
    else if(load==5&&hot<=20)v+=.104f;
    v+=.049f*min(2,vegetables)+.027f*(send==3)+.064f*((plates||send==5)&&hot<=20&&load!=5);
    return v;
}
struct Point30{World z;Cove30 c;int t,q,r;float gap;};
static int baseline30(const Net29&net,Cove30&mem,const World&z,int i,int t){
    float x[NX29],h[NA];mem.features(z,i,t,x,h);return net.choose(x,h,0,true);
}
static int one30(Cove30&mem,int i,int t,int opt,int begin,int peer,float r,float temp,int &done){
    World z=all[0];int a=mem.action(z,i,t,opt,t-begin);
    if(a<0&&t>begin)return -1;
    if(a<0)a=4;
    B acts[2],ev[2][NF];acts[i]=a;acts[1-i]=peers[peer].sample(z,t,temp,1-i,r);
    move24(acts,ev[0]);mem.note(z,all[0],i,a,t+1);done=mem.interrupt(z,all[0],i,a,t+1-begin,opt);
    return ev[0][5]+ev[1][5];
}
PUBLIC int pair30(int seed,int count,int horizon,int limit,int side,const int*init,const int*who,const float*temps,const Net29*net,float*obs,float*ys){
    rg.seed(seed);n=1;int row=0;
    for(int b=0;b<count;b++){
        int i=b%2,k=who[b],begin=0,pick=-1,delivered=0;
        float draws[400],sl[401],score[401];
        for(float &r:draws)r=rand25();
        Point30 pts[420];int entries=0;
        reset24(init+2*b);
        Cove30 mem;mem.initialize(all[0],i);assert(mem.side==side);
        int done=0,t=0;
        while(t<400){
            World z=all[0];
            if(pick<0){
                float x[NX29],h[NA],logits[NA+1];mem.features(z,i,t,x,h);logit30(*net,x,h,logits);
                pick=primary30(logits);begin=t;
                if(t>=9&&t<392&&z.hand[i]!=9){
                    int r=secondary30(mem,z,i,t,h,logits,pick);
                    if(r>=0){
                        float gap=logits[pick]-logits[r];
                        if(gap<3.5f||rand25()<.50f)pts[entries++]=Point30{z,mem,t,pick,r,gap};
                    }
                }
            }
            int reward=one30(mem,i,t,pick,begin,k,draws[t],temps[b],done);
            if(reward<0){pick=-1;continue;}
            if(done)pick=-1;
            delivered+=reward;t++;
            score[t]=delivered;sl[t]=delivered+(t==400?0:potential30(all[0],i,side));
        }
        int valid=0;
        for(int jj=0;jj<entries&&valid<limit;jj++){
            int idx=jj+rg()%(entries-jj);swap(pts[jj],pts[idx]);const auto &node=pts[jj];
            t=node.t;mem=node.c;all[0]=node.z;pick=node.r;begin=t;
            float x[NX29],h[NA],logits[NA+1];
            mem.features(node.z,i,t,x,h);logit30(*net,x,h,logits);
            embed30(mem,node.z,i,t,x,h,logits,node.q,node.r,obs+(size_t)row*D30);
            int end=min(400,t+horizon),mid=(t+end)/2;
            float orders=score[t],area=0.f,total=0.f,sharp=0.f,w=0.f;bool diff=false;
            while(t<end){
                if(pick<0){pick=baseline30(*net,mem,all[0],i,t);begin=t;}
                int reward=one30(mem,i,t,pick,begin,k,draws[t],temps[b],done);
                if(reward<0){pick=-1;continue;}
                if(done)pick=-1;
                ++t;orders+=reward;
                float d=orders+(t==400?0:potential30(all[0],i,side))-sl[t];
                float c=orders-score[t];
                area+=d;float hwt=t>mid?1.f:.45f;total+=hwt*d;sharp+=hwt*c;w+=hwt;
                diff|=fabs(d)>.0001f;
            }
            float*label=ys+row*9;
            label[0]=total/w;label[1]=sharp/w;label[2]=orders-score[t];
            label[3]=orders+(t==400?0:potential30(all[0],i,side))-sl[t];
            label[4]=node.t;label[5]=node.gap;label[6]=diff;label[7]=node.q;label[8]=node.r;
            valid++;row++;
        }
    }
    return row;
}
static const Residual30 *student30=nullptr;
static const Net29 *mentor30=nullptr;
static float floor30=0,slope30=0;
static int open30=0,close30=400;
static int alternatives30=0,active30=0;
PUBLIC void attach30(const Residual30*w,const Net29*p,float v,float b,int d,int e){
    student30=w;mentor30=p;floor30=v;slope30=b;open30=d;close30=e;alternatives30=active30=0;
}
PUBLIC int hits30(){return active30;}
struct Revision30:Cove30{
    int features(const World&z,int i,int t,float*x,float*h){
        int d=Cove30::features(z,i,t,x,h);
        if(!student30||!mentor30||z.hand[i]==9||t<open30||t>=close30)return d;
        float y[NA+1];logit30(*mentor30,x,h,y);
        int q=primary30(y),r=secondary30(*this,z,i,t,h,y,q);if(r<0)return d;
        float f[D30];embed30(*this,z,i,t,x,h,y,q,r,f);
        float p=student30->predict(f);alternatives30++;
        if(p>floor30+slope30*(y[q]-y[r])){h[r]+=100;active30++;}
        return d;
    }
};
#undef forkmemory
#undef resume25
#undef equivalent
#define forkmemory Revision30
#define resume25 forkReplay30
#define equivalent forkEqual30
#include "resume25.h"

