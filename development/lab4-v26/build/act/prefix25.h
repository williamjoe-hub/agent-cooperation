// Event-based cross-play training, independent from the deployed Python controller.
// One simulator per worker. Datasets include only our locally trained proxy peers.
#include "../coach/gym24.cpp"
#include <random>
#include <vector>
#include <cmath>
#include <array>
using std::vector;
constexpr int Z=96,U=MAXF*4;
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

