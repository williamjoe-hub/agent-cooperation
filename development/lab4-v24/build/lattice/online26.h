// Training only. Extend a job menu with four directional sidesteps and advance reservations.
#include "../macro/invent24.cpp"
namespace path26{
constexpr int A=16,X=384,H=96,L=64,O=24,NY=16;
static int reach[U][MAXF],degree[MAXF];
PUBLIC void config26(){
    config24();
    for(int v=0;v<length;v++)if(board[v]==1){
        degree[v]=0;int adjlist[MAXF],d[MAXF];fill(d,d+length,60);
        d[v]=0;adjlist[0]=v;int end=1;
        for(int j=0;j<end;j++){
            int u=adjlist[j];
            for(int a=0;a<4;a++){
                int r=adj[4*u][a]/4;
                if(!j&&r!=u)degree[v]++;
                if(d[r]>d[u]+1){d[r]=d[u]+1;adjlist[end++]=r;}
            }
        }
        for(int j=0;j<4;j++)copy(d,d+length,reach[4*v+j]);
    }
}
struct Memory: Record{
    int pos[2][32]={},recent[2][MAXF]={},ids[32]={},stall[2]={};
    int starts[2]={-1,-1},nochange=0;
    float rel[2][5]={},bump=0;
    int churn=0,sold=0,quiet=0,budget=0,move=4,cool=0;
    int prevOpt=-1,prevTarget=0,timeLost=0;
    int late[2]={},cycle=0;
    void note(const World&z,const World&y,int i,int a){
        int l=totalSteps&31;
        for(int j:{0,1}){
            int k=i^j,p=z.pose[k],c=y.pose[k],s=p/4,b=c/4;
            if(totalSteps>=32)recent[j][pos[j][l]]--;
            recent[j][b]++;pos[j][l]=b;
            for(int h=0;h<5;h++){
                int delta=closest[p][h]-closest[c][h];
                rel[j][h]=z.hand[k]!=y.hand[k]?0:.83f*rel[j][h]+delta;
            }
            if(y.hand[k]!=z.hand[k]){
                starts[j]=c;
                if(j){
                    int t=s+offset[p%4];
                    if(board[t]==2)churn=min(20,churn+4);
                    if(board[t]>=7)churn=max(0,churn-6);
                    if(board[t]==7)sold++;
                }
            }
            late[j]=b==s?min(late[j]+1,64):max(late[j]-2,0);
            stall[j]=b!=s&&recent[j][b]>=3?min(stall[j]+1,12):max(stall[j]-1,0);
        }
        churn=max(0,churn-(l%4==0));
        int signature=y.pose[i]/4*11+y.hand[i];
        int count=0;
        for(int h=0;h<min(18,totalSteps);h++)count+=ids[(totalSteps-1-h)&31]==signature;
        ids[l]=signature;cycle=count;
        Record::note(z,y,i,a);
        bump=.885f*bump+(blocked>0);
        timeLost=(blocked||age>1||cycle>=4)?min(30,timeLost+1):max(0,timeLost-1);
        cool=max(cool-1,0);
    }
};
struct Paths:TaskSet{
    Job plan[A];
};
static inline int block_score(int v,int q,const Memory&m){
    return m.recent[1][v]+int(v==q/4)*7;
}
int info(const World&z,int i,int t,const Memory&m,Paths&d,float*f,float*h){
    fill(h,h+A,-1.e5f);
    int k=features24(z,i,t,m,d,f,h);
    if(k>NX)return k+X;
    for(int j=0;j<7;j++)d.plan[j]=d.job[j];
    int s=z.pose[i],q=z.pose[i^1],me=z.hand[i],it=z.hand[i^1];
    bool risk=m.blocked||m.press||m.since>=19||m.cycle>=4||reach[s][q/4]<=2;
    int need=0,busy=0;
    for(int p=0;p<n_pots;p++){need+=max(0,z.stage[p]-20);busy+=z.stage[p]<=20;}
    float best=*max_element(h,h+7);
    // A player may bring a dish before the third onion, or prepare the next onion.
    // A reservation is only a request to travel until picking the item up.
    if(me==1){
        for(int j=0;j<2;j++){
            int key=j?5:3,pick=j?13:14;
            if(j&&busy)continue;
            if(!j&&need)continue;
            int dest=minDest(s,j?dish:food,j?ndish:nfood,q/4);
            auto v=paths(s,q/4)[dest];
            if(v.end<0)continue;
            int landed=closest[v.end][3];if(n_pots==2)landed=min(landed,closest[v.end][4]);
            int cost=v.d+landed;
            d.plan[pick]=Job{dest,0,key,dest,v.end,v.d,cost,cost,v.first,q/4};
            h[pick]=j?(it==3&&need<=2?-2.2f:-6.3f):(it==5?-1.1f:-4.8f);
            if(best<-100.f)h[pick]=-.5f;
        }
    }
    // Allow passing any held object across a wall with a genuine distance saving.
    if(me!=1){
        auto routes=paths(s,q/4);
        int bestgain=-100;
        for(int c=0;c<length;c++)if(board[c]==2&&!z.stock[c]){
            auto v=routes[c];if(v.end<0||v.d>9)continue;
            int cost=100;
            if(me==9){
                for(int p=0;p<npass;p++)cost=min(cost,link24[c][pass[p]]);
            }else for(int p=0;p<n_pots;p++)if((z.stage[p]>20)==(me==3))cost=min(cost,link24[c][design[p]]);
            int base=me==9?closest[s][2]:n_pots==2?min(closest[s][3],closest[s][4]):closest[s][3];
            int gain=base-v.d-cost;
            if(gain>bestgain&&gain>=0){
                bestgain=gain;
                d.plan[15]=Job{c,0,2,0,v.end,v.d,cost+v.d,cost+v.d,v.first,q/4,gain};
                h[15]=(me==9?-7.5f:-4.8f)+.35f*min(gain,7);
            }
        }
    }
    auto add=[&](float a){if(k<X)f[k]=a;k++;};
    add(m.cycle/12.f);add(m.bump*.15f);add(m.timeLost*.05f);add(m.churn*.05f);add(risk);
    add(reach[s][q/4]*.07f);add(m.sold*.1f);
    for(int j:{0,1}){
        int p=j?q:s,x=m.starts[j];int held=j?it:me;
        add(m.late[j]*.03f);add(m.stall[j]/12.f);add(m.recent[j][p/4]*.05f);
        for(int a=0;a<5;a++){
            add(clamp(m.rel[j][a],-4.f,4.f)*.25f);
            int d=x<0?0:closest[x][a]-closest[p][a];
            add(clamp(d,-18,18)*.07f);
            add(min(18,max(0,m.hold[j]-d))*.055f);
        }
        for(int a:{0,1,2,3,4}){
            int r=adj[p][a];
            add((r/4==p/4)?0:degree[r/4]*.25f);
            add((r/4==p/4)?0:m.recent[1-j][r/4]*.08f);
        }
    }
    for(int a=0;a<4;a++){
        int v=adj[s][a],fut=adj[q][q%4];
        bool possible=v/4!=s/4;
        bool jam=v/4==q/4;
        add(possible);add(jam);add(v/4==fut/4);add(a==s%4);
        add(m.recent[0][v/4]*.07f);add(m.recent[1][v/4]*.07f);
        for(int c=0;c<5;c++)add(clamp(closest[s][c]-closest[v][c],-2,2)*.5f);
        bool duplicate=false;
        for(int c=0;c<=6;c++)if(h[c]>-10&&d.plan[c].a==a)duplicate=true;
        if(possible&&risk&&!jam&&!duplicate){
            float penalty=m.blocked?2.45f:m.since>24?3.1f:4.9f;
            h[9+a]=-penalty-.045f*m.recent[0][v/4]-.1f*m.recent[1][v/4];
        }
    }
    for(int id:{0,1,2,3,4,5,6,13,14,15}){
        const auto&u=d.plan[id];
        add(u.c&&u.c==m.prevTarget);
        if(u.c){
            int p=s,mx=0,mn=9;
            for(int j=0;j<min(u.d-1,6);j++){
                int a=paths(p,u.avoid)[u.c].first;p=adj[p][a];
                mx=max(mx,block_score(p/4,q,m));
                mn=min(mn,degree[p/4]);
            }
            add(mx/24.f);add(min(4,mn)*.25f);add(u.d*.055f);
        }else{add(0);add(0);add(0);}
    }
    for(int j=0;j<4;j++)add(m.prevOpt==j);
    add(m.prevOpt>=7);add(m.prevOpt>=9);
    for(int j=0;j<2;j++){
        int a=3+j;
        add(m.total[1][a]/max(1.f,m.total[1][1]));add(m.total[1][2]/max(1.f,m.total[1][0]));
    }
    if(k<=X)fill(f+k,f+X,0.f);
    return k;
}
struct Head{
    float w[X][H],b[H],u[H][L],c[L],v[L][O],d[O];
    int act(const float *x,const float *prior,float sample,bool greedy)const{
        float a[H],h[L],z[O];memcpy(a,b,sizeof b);memcpy(h,c,sizeof c);memcpy(z,d,sizeof d);
        for(int i=0;i<X;i++)if(x[i])for(int j=0;j<H;j++)a[j]+=x[i]*w[i][j];
        for(int i=0;i<H;i++){
            float s=tanhf(a[i]);
            for(int j=0;j<L;j++)h[j]+=s*u[i][j];
        }
        for(int i=0;i<L;i++){
            float s=tanhf(h[i]);
            for(int j=0;j<A;j++)z[j]+=s*v[i][j];
        }
        for(int j=0;j<A;j++)z[j]+=prior[j];
        int arg=max_element(z,z+A)-z;
        if(greedy)return arg;
        float sum=0,top=z[arg];
        for(int j=0;j<A;j++){sum+=expf(z[j]-top);z[j]=sum;}
        for(int j=0;j<A;j++)if(z[j]>sample*sum)return j;
        return arg;
    }
};
int ctrl(const World&z,int i,int t,const Memory&m,const Job&job,int option,int span){
    if(option>=9&&option<13)return option-9;
    return control24(z,i,t,m,job,option,span);
}
bool restart(const World&z,const World&y,const Memory&m,int i,int a,const Job&job,int opt,int span){
    if(z.hand[i]!=y.hand[i]||m.blocked||opt>=7&&opt<13||span>=13)return true;
    if(job.avoid&&z.pose[1-i]/4!=y.pose[1-i]/4&&span>=3)return true;
    if(z.hand[i^1]!=y.hand[i^1] && span>=3)return true;
    if(m.age>=4&&a!=4)return true;
    return false;
}
}

