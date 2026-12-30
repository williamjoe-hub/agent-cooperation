#include "flint30.cpp"
#include <unordered_map>
// Enumerate deliveries at every face of important workstations. The path follows a moving partner.
static UC moves[CELLS][POSES][POSES];
static UC toward[CELLS][POSES][POSES];
struct Mach{
    int station[CELLS][4],deg[CELLS],rows[7][CELLS],nf[7],pots[2],boxes[81],nb;
    void build(){
        auto&g=grid;
        memset(this,0,sizeof(Mach));
        memset(moves,90,sizeof moves);memset(toward,4,sizeof toward);
        for(int t=0;t<4*g.N;t++)if(g.kind[t/4]==0){
            int c=g.at[t];if(g.kind[c])station[c][deg[c]++]=t;
        }
        for(int j=0;j<g.N;j++)if(g.kind[j]&&deg[j]){
            int x=g.kind[j];rows[x][nf[x]++]=j;
            if(x==1&&deg[j]>=2)boxes[nb++]=j;
        }
        int seq[POSES];
        for(int block=0;block<g.N;block++)if(!block||!g.kind[block]){
            for(int s=0;s<4*g.N;s++)if(!g.kind[s/4]&&s/4!=block){
                auto d=moves[block][s];auto a=toward[block][s];
                seq[0]=s;int n=1;d[s]=0;a[s]=5;
                for(int i=0;i<n;i++){
                    int c=seq[i];
                    for(int j=0;j<4;j++){
                        int q=g.next[c][j];if(q/4==block||d[q]<90)continue;
                        seq[n++]=q;d[q]=d[c]+1;a[q]=i?a[c]:j;
                    }
                }
            }
        }
    }
}mach;
PUB void start30(){mach.build();}
constexpr int MAXSTEP=32;
struct Order{
    S z;
    float rank,bonus;
    int time,count,parent;
    UC u[MAXSTEP],v[MAXSTEP],n;
};
static bool ge(const Order&a,const Order&b){return a.rank>b.rank||(a.rank==b.rank&&a.z.hash()<b.z.hash());}
struct Run{
    std::vector<Order> row[STAGES+8],history;
    std::unordered_map<UL,std::pair<int,int>>seen;
    int limit,total,depth,width,slot,mode;float best;Order winner;
    Tuning p;
    int item[2*CELLS],num;
    void add(int target,int s,int how){
        auto&g=grid;int d=g.d[s][target];
        for(int k=0;k<mach.deg[target];k++){
            int x=mach.station[target][k];
            if(moves[0][s][x]+1<=d+how)item[num++]=x;
        }
    }
    void propose(const S&z){
        num=0;auto&g=grid;
        auto offer=[&](int v,int deviation){
            for(int i=0;i<mach.nf[v];i++)add(mach.rows[v][i],z.a,deviation);
        };
        bool urgent=z.t<=20||(g.np==2&&z.u<=20);
        if(z.h==0){
            offer(2,mode&1?8:2);
            if(urgent||z.k==1||z.t==21||z.u==21)offer(3,mode&1?6:2);
            for(int j=0;j<z.n;j++)add(z.w[j]%81,z.a,2);
        }
        if(z.h==3)offer(4,1);
        if(z.h==1||z.h==2){
            if((z.h==1)==(z.t>20)||z.k==2&&z.h==1&&z.t<6)offer(5,mode&1?12:3);
            if(g.np==2&&((z.h==1)==(z.u>20)||z.k==2&&z.h==1&&z.u<6))offer(6,mode&1?12:3);
        }
        if(z.h&&z.n<4){
            for(int j=0;j<mach.nb;j++){
                int c=mach.boxes[j];if(z.get(c))continue;
                int d=g.d[z.a][c];if(d>10)continue;
                if(z.h==1){
                    if(g.ho[c]+d>min(g.dx[z.a][5],g.dx[z.a][6])+3&&!(mode&8))continue;
                }else if(z.h==2){
                    if(d>4||!(mode&8))continue;
                }else if(z.h==3){
                    if(g.soup[c]+d>=g.dx[z.a][4]+2)continue;
                }
                add(c,z.a,mode&8?4:1);
            }
            if((z.t<=20&&z.u<=20&&z.h==1 ||!urgent&&z.h==2)&&g.nf[z.a]){
                int c=(g.edge[z.a][0]>>4)&255;
                if(!z.get(c))add(c,z.a,0);
            }
        }
        if(mode&2)item[num++]=-2;
        if(mode&4)item[num++]=-4;
    }
    int steer(const S&z,int dest,int b,int waited)const{
        auto&g=grid;if(dest<0)return 4;
        int s=z.a,q=z.b;
        if(s==dest){
            int c=g.kind[g.at[s]];
            if(c>=5){
                int t=c==5?z.t:z.u;
                if((z.h==2&&t>0)||(z.h==1&&t<=20))return 4;
            }
            return 5;
        }
        int a=toward[0][s][dest];if(a>=4)return 4;
        int m=g.next[s][a],n=g.next[q][b],l=moves[0][s][dest];
        if(m/4!=n/4&&(!waited||n/4!=dest/4))return a;
        int w=moves[n/4][s][dest];
        if(w<90&&(w<=l+1+(m/4==n/4?4:0)||waited))return toward[n/4][s][dest];
        int top=100,v=4;
        for(int j=0;j<5;j++){
            int u=g.next[s][j];if(u/4==n/4)continue;
            int price=moves[0][u][dest]*4+(j==4)+(u/4==s/4&&waited?5:0);
            if(price<top){top=price;v=j;}
        }
        return v;
    }
    void branch(const Order&par,int target,int idx,int bucket){
        auto&g=grid;Order q=par;q.parent=idx;q.n=0;S&z=q.z;
        int idle=0;
        for(int j=0;j<MAXSTEP;j++){
            int raw=g.intent(z);int b=raw>5?4:raw;
            int a=steer(z,target,b,idle);
            if(a==4)idle++;else idle=0;
            int hand=z.h,mate=z.k,jam=0;
            q.u[j]=a;q.v[j]=b;q.n++;
            q.count+=g.step(z,a,b,jam);q.time++;
            q.bonus+=q.count*p.pref-(raw==7?p.bump:0)-jam*p.jam-(a==4?p.wait:0);
            bool done=hand!=z.h;
            if(q.time>=depth){
                float frac=limit==depth?.009f:1.f;
                float rank=q.count+frac*rate(z,p)+q.bonus*(limit==depth?.32f:1.f);
                if(rank>best){best=rank;winner=q;}
                return;
            }
            if(target<0&&j+1>=-target||done)break;
            if(a==5||idle>10||j+1==MAXSTEP)return;
            if(mate!=z.k&&mode&16&&j>=2)break;
        }
        if(z==par.z)return;
        total++;
        UL key=z.hash();auto v=seen.find(key);
        if(v!=seen.end()){
            auto [n,t]=v->second;
            if(n>q.count||n==q.count&&t<=q.time)return;
            v->second={q.count,q.time};
        }else seen.emplace(key,std::make_pair(q.count,q.time));
        q.rank=q.count+(limit-q.time<28?max(.09f,(limit-q.time)/28.f):1.f)*rate(z,p)+q.bonus-p.risk*q.time;
        int b=max(bucket+1,q.time/slot);
        row[b].push_back(q);
    }
    int search(S z,int bw,int cap,int left,int quantum,int kind,Path&out,const Tuning&cost){
        limit=left;depth=min(left,cap);slot=quantum;mode=kind;
        width=bw;p=cost;total=0;
        history.clear();seen.clear();
        history.reserve((depth+1)*width);seen.reserve(depth*width*3);
        Order root{};root.parent=-1;root.z=z;row[0].push_back(root);best=-1.e9f;
        for(int j=0;j<=depth;j++){
            auto &batch=row[j];if(batch.empty())continue;
            int n=int(batch.size());
            if(n>width){std::nth_element(batch.begin(),batch.begin()+width,batch.end(),ge);n=width;}
            for(int k=0;k<n;k++){
                int index=int(history.size());
                history.push_back(batch[k]);
                const auto&par=batch[k];
                propose(par.z);
                for(int r=0;r<num;r++)branch(par,item[r],index,j);
            }
            batch.clear();
        }
        if(best< -1000)return beam(z,max(16,width),cap,left,out,p);
        out.n=depth;out.score=winner.count;
        for(auto u=winner;u.parent>=0;u=history[u.parent]){
            for(int t=u.time-u.n,j=0;t<u.time;t++,j++){
                out.a[t]=u.u[j];out.b[t]=u.v[j];
            }
        }
        return total;
    }
}run30;
PUB int guide30(const S*in,int n,int style,int width,int depth,int left,int repl,int quantum,int kind,const Tuning*p,
               const float*noise,int*out,S*states,UC*acts,int*post){
    grid.style=style;
    for(int k=0;k<n;k++){
        S z=in[k];int count=0,calls=0,j=0,bumps=0,extras=0,stuck=0;
        Path r{};
        for(int t=0;t<left;t++){
            int a0=grid.intent(z),b=a0>5?4:a0;
            if(noise){
                const float *u=noise+(k*left+t)*2;float e=style==0?.05f:(style==1?.035f:.025f);
                if(a0==6)e+=.15f*(1.f-e);if(a0==7)e+=(style==2?.10f:.25f)*(1.f-e);
                if(u[0]<e)b=int(u[1]*5)%5;
            }
            if(j>=r.n||j>=repl){
                int m=run30.search(z,width,depth,left-t,quantum,kind,r,p?*p:preset);if(m<0)return -1;
                j=0;calls++;extras+=m;
            }
            if(states)states[k*left+t]=z;
            int a=r.a[j];if(acts){acts[2*(k*left+t)]=a;acts[2*(k*left+t)+1]=b;}
            if((a0>5?4:a0)!=r.b[j])return -5;
            int jam=0;S before=z;
            count+=grid.step(z,a,b,jam);if(post)post[k*left+t]=count;
            bumps+=jam;
            if(b!=r.b[j]){
                int test=0;grid.step(before,a,r.b[j],test);if(!(before==z))j=r.n;
            }
            j++;
        }
        out[k*4]=count;out[k*4+1]=calls;out[k*4+2]=bumps;out[k*4+3]=extras;
    }
    return 0;
}
