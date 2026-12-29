// Event-based cross-play training, independent from the deployed Python controller.
// One simulator per worker. Datasets include only our locally trained proxy peers.
#include "gym24.cpp"
#include <random>
#include <vector>
#include <cmath>
#include <array>
using std::vector;
constexpr int Z=80,U=MAXF*4;
struct Net {
    float A[MAXF*26][Z],a[Z],B[Z][Z],b[Z],C[Z][6],c[6];
    int sample(World& z,int turn,float temp,int j,float u){
        float x[Z],y[Z],r[6];
        memcpy(x,a,sizeof x);memcpy(y,b,sizeof y);memcpy(r,c,sizeof r);
        auto add=[&](int cell,int idx,float v=1.f){
            if(v)for(int k=0;k<Z;k++)x[k]+=v*A[26*cell+idx][k];
        };
        for(int i=0;i<2;i++){
            int s=z.pose[i^j],h=z.hand[i^j];
            add(s/4,i);add(s/4,2+4*i+s%4);
            if(h==3)add(s/4,23);else if(h==5)add(s/4,22);else if(h==9){add(s/4,18,3);add(s/4,21);}
        }
        for(int i=0;i<n_pots;i++){
            int c=design[i],p=z.stage[i];
            if(p>=20)add(c,16,23-p);
            else{add(c,18,3);add(c,20,p);if(!p)add(c,21);}
        }
        for(int f=0;f<length;f++)if(z.stock[f]){
            add(f,11,-1);
            if(z.stock[f]==9){add(f,18,3);add(f,21);}
            else add(f,z.stock[f]==5?22:23);
        }
        if(turn>360)add(0,25);
        for(int i=0;i<Z;i++){
            float v=tanhf(x[i]);
            for(int k=0;k<Z;k++)y[k]+=v*B[i][k];
        }
        for(int i=0;i<Z;i++){
            float v=tanhf(y[i]);
            for(int k=0;k<6;k++)r[k]+=v*C[i][k];
        }
        float m=*max_element(r,r+6),tot=0;
        for(float&v:r){tot+=expf((v-m)/temp);v=tot;}
        for(int i=0;i<6;i++)if(u*tot<r[i])return i;
        return 4;
    }
};
static vector<Net> peers;
PUBLIC void bank24(int count,const float* data){
    peers.resize(count);
    for(auto& p:peers){
        auto take=[&](float *a,int size){memcpy(a,data,sizeof(float)*size);data+=size;};
        take(p.A[0],length*26*Z);take(p.a,Z);take(p.B[0],Z*Z);take(p.b,Z);take(p.C[0],Z*6);take(p.c,6);
        // Fold board constants into the first bias.
        for(int c=0;c<length;c++){
            int idx=board[c]==2?11:board[c]==4?12:board[c]==6?14:board[c]==7?15:board[c]==8?10:-1;
            if(idx>=0)for(int k=0;k<Z;k++)p.a[k]+=p.A[26*c+idx][k];
            if(c)for(int k=0;k<Z;k++)p.A[25][k]+=p.A[26*c+25][k];
        }
    }
}
// Walk with facing constraints. The first path returned by the BFS wins ties.
struct Route{int16_t end;B d,first;};
static Route table[MAXF][U][MAXF];
static bool made[MAXF][U];
static int food[MAXF],dish[MAXF],pass[MAXF],nfood,ndish,npass;
static int closest[U][5];
static Route *paths(int s,int block=0){
    if(!made[block][s]){
        made[block][s]=true;
        auto dest=table[block][s];
        for(int i=0;i<length;i++)dest[i]={-1,90,4};
        int q[U],end=1;
        B first[U],dist[U]={};dist[s]=1;q[0]=s;first[s]=5;
        for(int j=0;j<end;j++){
            int u=q[j],f=u/4+offset[u%4];
            if(board[f]!=1&&dest[f].d==90)dest[f]={(int16_t)u,dist[u],first[u]};
            for(int a=0;a<4;a++){
                int w=adj[u][a];if(w/4==block||dist[w])continue;
                q[end++]=w;dist[w]=dist[u]+1;first[w]=j?first[u]:a;
            }
        }
    }
    return table[block][s];
}
PUBLIC void chart24(){
    nfood=ndish=npass=0;
    memset(made,0,sizeof made);
    for(int c=0;c<length;c++){
        if(board[c]==4)food[nfood++]=c;
        if(board[c]==6)dish[ndish++]=c;
        if(board[c]==7)pass[npass++]=c;
    }
    for(int s=0;s<4*length;s++)if(board[s/4]==1){
        auto p=paths(s);int *d=closest[s];
        fill(d,d+5,90);
        for(int j=0;j<nfood;j++)d[0]=min(d[0],(int)p[food[j]].d);
        for(int j=0;j<ndish;j++)d[1]=min(d[1],(int)p[dish[j]].d);
        for(int j=0;j<npass;j++)d[2]=min(d[2],(int)p[pass[j]].d);
        for(int j=0;j<n_pots;j++)d[3+j]=p[design[j]].d;
    }
}
struct Memo{
    float total[2][7]={};
    int still[2]={},hold[2]={},blocked=0,since=0,jam=0;
    void watch(const World& z,const World& y,int i,int a){
        bool change=false;
        for(int p=0;p<2;p++){
            int j=p^i,s=z.pose[j],l=y.pose[j],h=z.hand[j],v=y.hand[j];
            int c=s/4+offset[s%4];
            still[p]=s/4==l/4?still[p]+1:0;
            hold[p]=h==v?hold[p]+1:0;
            total[p][6]+=s/4!=l/4;
            if(h==v)continue;
            float* b=total[p];
            bool station=board[c]==8,goal=board[c]==7;
            b[0]+=v==3;b[1]+=v==5;
            b[2]+=h==3&&station;
            b[3]+=v==9&&station;
            b[4]+=h==9&&goal;
            b[5]+=h!=1&&board[c]==2;
            change|=station||goal;
        }
        since=change?0:since+1;
        bool hit=adj[z.pose[i]][a]/4!=y.pose[i]/4;
        blocked=hit?blocked+1:0;
        jam=hit?min(6,jam+2):max(jam-1,0);
    }
};
constexpr int NA=7,NX=128;
struct Pick{
    int site[NA]={};
    int dist[NA]={};
    bool valid[NA]={};
    int best[NA]={};
    void suggest(int opt,int c,int d,int priority){
        if(!valid[opt]||priority<best[opt]||(priority==best[opt]&&c<site[opt])){
            site[opt]=c;dist[opt]=d;best[opt]=priority;valid[opt]=true;
        }
    }
};


static int option24(const World&z,int i,int t,const Memo&r,Pick& a,float *x,float*prior){
    int s=z.pose[i],q=z.pose[i^1],h=z.hand[i],g=z.hand[i^1];
    auto d=paths(s),e=paths(q);
    int need=0,due=24,hot=0;
    for(int j=0;j<n_pots;j++){
        int p=z.stage[j];need+=max(0,p-20);due=min(due,p);hot+=p<=20;
    }
    int loose[10]={};
    auto nearest=[&](int c,int ask){
        int end=d[c].end,w=d[c].d;
        if(end==-1)return;
        int k=24;
        if(ask==0||ask==1)for(int j=0;j<n_pots;j++){
            int p=z.stage[j];
            if((p>20)==(ask==0))k=min(k,closest[end][3+j]);
        }
        else if(ask==2)k=closest[end][2];
        else k=0;
        a.suggest(ask,c,w,10*w+min(35,k*5));
    };
    if(h==1){
        if(need||due<12)for(int j=0;j<nfood;j++)nearest(food[j],0);
        if(due<=20||due==21&&g==3)for(int j=0;j<ndish;j++)nearest(dish[j],1);
    }
    if(h==9)for(int j=0;j<npass;j++)nearest(pass[j],5);
    for(int j=0;j<n_pots;j++){
        int p=z.stage[j],c=design[j];
        if((h==3&&p>20)||(h==5&&p<=20))nearest(c,3+j);
    }
    for(int c=0;c<length;c++)if(board[c]==2){
        int m=z.stock[c];
        if(m)loose[m]++;
        if(h==1){
            if(m==9)nearest(c,2);
            if(m==3&&need)nearest(c,0);
            if(m==5&&due<=20)nearest(c,1);
        }else if(!m&&((h==3&&(hot||!need))||(h==5&&need))){
            int f=d[c].end;if(f>=0){
                int dest=h==3?1:0;
                int cost=10*d[c].d+min(40,closest[f][dest]*5);
                a.suggest(6,c,d[c].d,cost);
            }
        }
    }
    int live=0,k=0;
    auto put=[&](float f){x[k++]=f;};
    put(i);put(n_pots==2);put(min(t,120)/120.f);put(t>344);put(t>371);put((400-t)/400.f);
    for(int hh:{h,g})for(int v:{1,3,5,9})put(hh==v);
    put(s/4%width*.1f);put(s/4/width*.1f);put(q/4%width*.1f);put(q/4/width*.1f);
    for(int ss:{s,q})for(int j=0;j<4;j++)put(ss%4==j);
    for(int j=0;j<4;j++)put(adj[s][j]/4==q/4);
    for(int j=0;j<4;j++)put(adj[s][j]/4==s/4);
    for(int j=0;j<2;j++){
        int p=j<n_pots?z.stage[j]:24;
        int c=design[j<n_pots?j:0];
        for(int v:{23,22,21,0})put(v==p);
        put(p<=20);put(min(20,p)*.05f);
        int x0=min(18,closest[s][j+3]),x1=min(18,closest[q][j+3]);
        put(x0*.08f);put(x1*.08f);
        put(clamp((p-x0-(h==5?0:closest[s][1]))*.1f,-1.f,1.f));
        put(clamp((p-x1-(g==5?0:closest[q][1]))*.1f,-1.f,1.f));
        put(p<=20&&min(x0,x1)>=p);
        put(x0<=x1);
        put(closest[d[c].end][2]*.1f);put(closest[d[c].end][0]*.1f);
    }
    for(int ss:{s,q})for(int j=0;j<3;j++)put(.08f*min(18,closest[ss][j]));
    put(hot*.5f);put(need/6.f);put(due/23.f);
    for(int v:{3,5,9})put(min(2,loose[v])*.5f);
    float inv=1.f/max(40,t);
    for(int j=0;j<2;j++){
        put(min(1.f,r.hold[j]*.05f));put(min(1.f,r.still[j]*.1f));
        for(int b=0;b<7;b++)put(min(1.5f,r.total[j][b]*inv*(b==6?1.f:b==0||b==2?13.f:32.f)));
    }
    put(min(r.since,40)*.025f);put(r.jam/6.f);
    for(int j=0;j<NA;j++){
        live+=a.valid[j];
        put(a.valid[j]);put(a.valid[j]?min(18,a.dist[j])*.08f:0.f);
        put(a.valid[j]?(adj[s][d[a.site[j]].first]/4==q/4):0.f);
        put(a.valid[j]?(e[a.site[j]].d<a.dist[j]):0.f);
        prior[j]=a.valid[j]?0.f:-1.e6f;
    }
    if(a.valid[1])prior[1]+=(due<8?1.f:-.55f)-(g==5&&hot<2?2.f:0.f);
    if(a.valid[2])prior[2]+=2.f;
    for(int j=0;j<n_pots;j++)if(a.valid[3+j]){
        int p=z.stage[j];
        prior[3+j]-=.22f*a.dist[3+j]+(h==3?.67f*(p-21):.19f*max(0,p-a.dist[3+j]));
    }
    if(a.valid[6])prior[6]-=2.9f;
    if(a.valid[0]&&!need)prior[0]-=1.8f;
    while(k<NX)x[k++]=0.f;
    return k;
}
static int navigate(const World& z,int i,int goal,int opt,int stick,const Memo&r){
    int s=z.pose[i],q=z.pose[i^1],h=z.hand[i];
    if(!goal)return -1;
    int m=z.stock[goal];
    if(board[goal]==2&&((opt==6&&m!=0)||(opt!=6&&m!=(opt==0?3:opt==1?5:9))))return -1;
    int timer=board[goal]==8?z.stage[pot[goal]]:-1;
    if(timer!=-1&&((timer>20)!=(h==3)))return -1;
    if(stick>19)return -1;
    auto ray=paths(s)[goal];
    int a=ray.first;
    if(a==5&&h==5&&timer>0)return 4;
    if(adj[s][a]/4==q/4||r.blocked){
        auto det=paths(s,q/4)[goal];
        if(det.d<=ray.d+2+(r.blocked?3:0))return det.first;
        if(r.blocked>=2)return -1;
    }
    return a;
}
static int escape(const World& z,int i,int t,const Memo&r){
    int s=z.pose[i],q=z.pose[1-i];
    int e=4,w=-10000;
    for(int a=0;a<4;a++){
        int b=adj[s][a]/4;if(b==s/4||b==q/4)continue;
        int c=abs(b%width-(q/4)%width)+abs(b/width-(q/4)/width);
        int free=0;for(int j=0;j<4;j++)free+=board[b+offset[j]]==1;
        int y=10*c+4*free-((a+t)%4);if(y>w)e=a,w=y;
    }
    return e;
}


// Fixed-width shared MLP over macro-decision epochs.
constexpr int H=64;
struct Brain {
    float A[NX][H],a[H],B[H][H],b[H],C[H][8],c[8];
    int choose(const float*x,const float*prior,float u,bool greedy)const{
        float h[H],w[H],v[8];memcpy(h,a,sizeof h);memcpy(w,b,sizeof w);memcpy(v,c,sizeof v);
        for(int i=0;i<NX;i++)if(x[i])for(int j=0;j<H;j++)h[j]+=A[i][j]*x[i];
        for(int i=0;i<H;i++){float s=tanhf(h[i]);for(int j=0;j<H;j++)w[j]+=B[i][j]*s;}
        for(int i=0;i<H;i++){float s=tanhf(w[i]);for(int j=0;j<8;j++)v[j]+=C[i][j]*s;}
        for(int j=0;j<NA;j++)v[j]+=prior[j];
        int best=max_element(v,v+NA)-v;
        if(!greedy){
            float mass=0,m=v[best];for(int j=0;j<NA;j++){mass+=expf(v[j]-m);v[j]=mass;}
            for(int j=0;j<NA;j++)if(u*mass<v[j])return j;
        }
        return best;
    }
};
static mt19937 rng;
static float rd(){return float(rng()>>8)*(1.f/16777216.f);}
constexpr int NY=16;
PUBLIC int play24(int seed,int batches,int greedy,const int* init,const int* partner,const float* temps,
        const Brain* fn,float*obs,float*hints,float*roll,int*counts){
    int used=0;rng.seed(seed);n=1;
    for(int j=0;j<batches;j++){
        reset24(init+2*j);
        int t=0,i=j%2,q=partner[j],start=used;
        Memo m;
        while(t<400){
            float *f=obs+NX*used,*h=hints+NA*used,*y=roll+NY*used;
            Pick rules;
            int d=option24(all[0],i,t,m,rules,f,h);
            if(d!=NX)return -d;
            int opt=fn->choose(f,h,rd(),greedy);
            int target=rules.site[opt],begin=t;
            fill(y,y+NY,0.f);
            y[0]=opt;y[1]=t;y[2]=j;y[3]=q;
            while(t<400){
                World z=all[0];
                int a=navigate(z,i,target,opt,t-begin,m);
                if(a<0){
                    if(t>begin)break;
                    a=escape(z,i,t,m);
                }
                B acts[2],raw[2][NF];
                acts[i]=a;
                int b=4;
                if(q>=0)b=peers[q].sample(z,t,temps[j],1-i,rd());
                else if(q==-2)b=rng()%5;
                else if(q==-3&&rd()<.13f)b=rng()%5;
                acts[i^1]=b;
                move24(acts,raw[0]);
                m.watch(z,all[0],i,a);
                t++;
                for(int side=0;side<2;side++){
                    auto v=raw[i^side];
                    int id=5+4*side;
                    y[id]+=v[2];y[id+1]+=v[3];y[id+2]+=v[4];y[id+3]+=v[5];
                }
                y[13]+=raw[i][7];y[14]+=raw[i][8];y[15]+=raw[i][6];
                if(z.hand[i]!=all[0].hand[i]||m.blocked>=3||!target||t-begin>=20)break;
                if(h[opt]<-100)break;
            }
            y[4]=t-begin;
            used++;
        }
        counts[j]=used-start;
    }
    return used;
}
static Memo online;
PUBLIC int action24(const int* buf,int i,int t,int last,int *store,const Brain*fn,float*x,float*prior){
    World z={};
    z.pose[0]=buf[0];z.pose[1]=buf[1];z.hand[0]=buf[2];z.hand[1]=buf[3];z.stage[0]=buf[4];z.stage[1]=buf[5];
    for(int c=0;c<length;c++)z.stock[c]=B(buf[6+c]);
    if(last<0){online=Memo{};store[0]=0;}
    else{
        online.watch(all[0],z,i,last);
        if(z.hand[i]!=all[0].hand[i]||online.blocked>=3)store[0]=0;
    }
    all[0]=z;
    int a=navigate(z,i,store[0],store[1],t-store[2],online);
    if(a>=0)return a;
    Pick pick;
    if(option24(z,i,t,online,pick,x,prior)!=NX)return -1;
    store[1]=fn->choose(x,prior,0,true);
    store[0]=pick.site[store[1]];store[2]=t;
    a=navigate(z,i,store[0],store[1],0,online);
    if(a<0)a=escape(z,i,t,online);
    return a+10;
}

