// Offline full-action search against the observation-only rule model.
// State is expressed in first-person coordinates. A planner receives no random numbers.
#include <algorithm>
#include <array>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
using std::min;using std::max;
using UL=uint64_t;
using UC=unsigned char;
constexpr int POSES=324, CELLS=81, STAGES=402;
#define PUB extern "C" __declspec(dllexport)
struct S{
    uint16_t a,b;
    UC h,k,t,u;
    UC w[6]; // sorted loose items encoded by cell + 81*(h-1); zero terminates
    UC n,turn;
    UL pose()const{UL v;memcpy(&v,this,8);return v;}
    UL shelves()const{UL v;memcpy(&v,w,8);return v;}
    bool operator==(const S&other)const{return pose()==other.pose()&&shelves()==other.shelves();}
    UL hash()const{
        UL x=pose()^(shelves()*0xa9b21e4edcead361ULL);
        x^=x>>31;x*=0x9e3779b97f4a7c15ULL;x^=x>>28;return x;
    }
    UC get(int c)const{
        for(int j=0;j<n;j++)if(int(w[j]%81)==c)return w[j]/81+1;return 0;
    }
    bool shelf(int c,UC&v){
        if(v){
            if(n==6||get(c))return false;
            int x=c+81*(v-1),i=n++;while(i&&w[i-1]>x){w[i]=w[i-1];--i;}w[i]=UC(x);v=0;return true;
        }
        for(int i=0;i<n;i++)if(w[i]%81==c){
            v=w[i]/81+1;while(i+1<n){w[i]=w[i+1];++i;}w[--n]=0;return true;
        }
        return false;
    }
};
static_assert(sizeof(S)==16);
struct Grid{
    int width,N,kind[CELLS],dir[4],next[POSES][6],at[POSES],cost[POSES][CELLS],d[POSES][CELLS];
    int pots[2],np,best[POSES][7],dx[POSES][7],edge[POSES][7],nf[POSES];
    int ho[CELLS],dish[CELLS],soup[CELLS],around[CELLS];
    int style=0;
    void init(const int *v,const int *m,const int *r,const int *path){
        width=v[0]; N=v[1];np=0;
        dir[0]=-width;dir[1]=width;dir[2]=1;dir[3]=-1;
        for(int i=0;i<N;i++){
            kind[i]=v[i+2];if(kind[i]>=5)pots[np++]=i;
        }
        for(int s=0;s<N*4;s++)if(!kind[s/4]){
            at[s]=s/4+dir[s%4];for(int a=0;a<6;a++)next[s][a]=m[s*6+a];
            std::fill(best[s],best[s]+7,9999999);
            std::fill(dx[s],dx[s]+7,90);
            int all[81],n=0;
            for(int c=0;c<N;c++)if(kind[c]){
                int k=kind[c],x=r[s*81+c];cost[s][c]=x;
                d[s][c]=path[s*81+c];dx[s][k]=min(dx[s][k],d[s][c]);
                best[s][k]=min(best[s][k],x);
                if(k==1)all[n++]=x;
            }
            std::sort(all,all+n);nf[s]=min(n,7);
            for(int j=0;j<nf[s];j++)edge[s][j]=all[j];
        }
        for(int c=0;c<N;c++)if(kind[c]==1){
            around[c]=0;ho[c]=soup[c]=dish[c]=90;
            for(int i=0;i<4;i++){
                int x=c-dir[i];if(x<0||x>=N||kind[x]||abs(x%width-c%width)>1)continue;
                int s=x*4+i;around[c]++;
                ho[c]=min(ho[c],min(dx[s][5],dx[s][6]));
                soup[c]=min(soup[c],dx[s][4]);dish[c]=min(dish[c],min(dx[s][5],dx[s][6]));
            }
        }
    }
    // Exact deterministic intent before exploratory moves. Does not access a peer RNG.
    inline int intent(const S&z)const{
        int q=z.b,k=z.k;
        bool need=z.t>20||(np==2&&z.u>20),busy=z.t<=20||(np==2&&z.u<=20);
        int x=9999999;
        if(k==3)x=best[q][4];
        else if(k){
            if(k==1){
                if(z.t>20)x=best[q][5];
                if(np==2&&z.u>20)x=min(x,best[q][6]);
            }else{
                int mult=style==2?4096:8192;
                if(z.t<=20)x=best[q][5]+z.t*mult;
                if(np==2&&z.u<=20)x=min(x,best[q][6]+z.u*mult);
            }
            if(x==9999999){
                for(int j=0;j<nf[q];j++){
                    int y=edge[q][j]; if(!z.get((y>>4)&255)){x=y;break;}
                }
            }
        }else{
            bool plate=busy&&z.h!=2;
            if(need)x=best[q][2]+40960;
            if(plate)x=min(x,best[q][3]-(style==1?70:30)*4096);
            for(int i=0;i<z.n;i++){
                int u=z.w[i],c=u%81,h=u/81;
                if(h==0&&need)x=min(x,cost[q][c]);
                if(h==1&&plate)x=min(x,cost[q][c]-(style==1?80:40)*4096);
                if(h==2)x=min(x,cost[q][c]-(style==1?200:120)*4096);
            }
        }
        if(x==9999999)return 6;
        int a=x&15;
        if(a<4&&next[q][a]/4==z.a/4)return 7;
        return a;
    }
    inline int touch(S&z,int seat)const{
        int c=at[seat?z.b:z.a],x=kind[c];UC &h=seat?z.k:z.h;
        if(x==1){z.shelf(c,h);return 0;}
        if(!h){if(x==2||x==3)h=x-1;return 0;}
        if(h==3&&x==4){h=0;return 1;}
        if(x>=5){
            UC &t=x==5?z.t:z.u;
            if(h==1&&t>20){--t;h=0;}
            else if(h==2&&t==0){t=23;h=3;}
        }
        return 0;
    }
    inline int step(S&z,int a,int b,int&jam)const{
        int s=z.a,q=z.b,x=next[s][a],y=next[q][b];
        int ret=0;
        if(b==5&&z.turn)ret+=touch(z,1);
        if(a==5)ret+=touch(z,0);
        if(b==5&&!z.turn)ret+=touch(z,1);
        bool hit=(x/4==y/4)||(x/4==q/4&&y/4==s/4);
        jam=hit?1:0;
        z.a=hit?s/4*4+x%4:x;z.b=hit?q/4*4+y%4:y;
        if(z.t&&z.t<=20)--z.t;
        if(z.u&&z.u<=20)--z.u;
        return ret;
    }
    inline int movable(const S&z)const{
        int c=at[z.a],x=kind[c];
        if(x==0)return 0;
        if(x==1)return z.h?z.n<5&&!z.get(c):z.get(c)!=0;
        if(!z.h)return x==2||x==3;
        if(z.h==3)return x==4;
        int t=x==5?z.t:z.u;
        return x>=5&&((z.h==1&&t>20)||(z.h==2&&!t));
    }
};
static Grid grid;
PUB int init30(const int*v,const int*m,const int*r,const int*d){grid.init(v,m,r,d);return grid.np;}
PUB int assess30(S*states,int n,int style,int*ans){
    grid.style=style;
    for(int j=0;j<n;j++){
        int *r=ans+5*j;auto &z=states[j];r[0]=grid.intent(z);r[1]=grid.movable(z);
        r[4]=grid.step(z,r[2],r[3],r[1]);
    }
    return sizeof(S);
}


struct Tuning{
    float onion=.177f,cooked=.712f,age=.0071f,served=.967f;
    float feed=.112f,plate=.078f,meter=.0097f,stock=.035f;
    float pref=.0031f,risk=.046f,jam=.020f,bump=.019f;
    float shelf=.006f,wait=.001f,group=0.f,hurry=.007f;
};
struct Node{
    S z;
    float extra,rank;
    short count,parent;
    UC a,b;
};
struct Slice{int16_t parent;UC a,b;};
struct Path{
    UC a[STAGES],b[STAGES];int n,score;
};
static Tuning preset;
inline float rate(const S&z,const Tuning&p){
    auto &g=grid;
    int want=0,active=0,low=25,far=0;float floor=0.f;
    int term[2]{z.t,z.u};
    for(int i=0;i<g.np;i++){
        int t=term[i];
        if(t>20){floor+=(23-t)*p.onion;want+=t-20;}
        else{
            active++;low=min(t,low);floor+=p.cooked-p.age*t;
            int e=80;
            for(int j=0;j<2;j++){
                int h=j?z.k:z.h,s=j?z.b:z.a;
                if(h==2)e=min(e,g.dx[s][5+i]);
                if(h==0)e=min(e,g.dx[s][3]+4);
            }
            far+=min(14,max(0,e-t));
        }
    }
    floor-=far*p.meter*.57f;
    float surplus=0.f;
    for(int j=0;j<z.n;j++){
        int c=z.w[j]%81,k=z.w[j]/81;
        if(k==0)surplus+=p.stock*max(.25f,1.45f-.095f*g.ho[c]+.26f*(g.around[c]>1));
        else if(k==1)surplus+=active?.35f*p.stock:0;
        else floor+=p.served-.086f-p.meter*g.soup[c];
    }
    floor+=min(surplus,3.8f*p.stock);
    for(int i=0;i<2;i++){
        int u=i?z.k:z.h,w=i?z.h:z.k,s=i?z.b:z.a;auto d=g.dx[s];
        if(u==3){floor+=p.served-p.meter*d[4];continue;}
        if(u==1){
            int e=99;
            if(z.t>20)e=d[5];
            if(g.np==2&&z.u>20)e=min(e,d[6]);
            if(e==99)e=min(10,min(d[5],d[6])+max(0,low/3)+1);
            floor+=p.feed-p.meter*min(e,14)+.012f*(want>0);
        }else if(u==2){
            int e=99;
            for(int j=0;j<g.np;j++)if(term[j]<=20)e=min(e,max(0,d[5+j]-term[j]));
            floor+=p.plate*(active>0?1:.23f)-p.meter*.67f*min(e,9);
        }else{
            int e=want?d[2]:90;
            if(active&&w!=2)e=min(e,d[3]);
            for(int j=0;j<z.n;j++){
                int k=z.w[j]/81;
                if(!k&&want ||k==1&&active ||k==2)e=min(e,g.d[s][z.w[j]%81]);
            }
            if(e==90)e=min(d[2],d[3])+2;
            floor+=p.meter*(3.f-.78f*min(12,e))+.004f*(w!=0);
        }
    }
    return floor;
}
static std::vector<Node> open,closed;
static std::vector<Slice> tree;
struct Unique{UL key;int layer,index;};
static std::vector<Unique> table;
static int mark=0;
inline bool better(const Node&x,const Node&y){
    return x.rank>y.rank||(x.rank==y.rank&&x.z.hash()<y.z.hash());
}
static int beam(S root,int width,int horizon,int left,Path&out,const Tuning&p){
    auto &g=grid;
    const int limit=std::min(left,horizon);
    int cap=256;while(cap<32*width)cap*=2;
    if(int(table.size())<cap)table.resize(cap);
    open.resize(1);closed.resize(6*width);tree.resize(limit*width);
    open[0]=Node{root,0,0,0,0,0,0};
    int total=0;
    for(int j=0;j<limit;j++){
        int n=0;mark++;
        if(mark>1000000000){memset(table.data(),0,table.size()*sizeof(Unique));mark=1;}
        float r=left-j>=40?1.f:max(.015f,min(1.f,(left-j-1)*.039f));
        bool last=j+1==limit;
        for(int idx=0;idx<int(open.size());idx++){
            Node now=open[idx];
            const S&z=now.z;
            int raw=g.intent(z),b=raw>=6?4:raw;
            int acts=g.movable(z)?6:5;
            for(int a=0;a<acts;a++){
                int v=g.next[z.a][a];
                if(a<4&&v==z.a)continue;
                if(a<4&&v/4==z.a/4&&g.kind[g.at[v]]==0)continue;
                S y=z;int jam=0,earned=g.step(y,a,b,jam);
                int count=now.count+earned;
                if(a<4&&jam&&y.a==z.a)continue;
                int transaction=(z.h!=y.h)+(z.k!=y.k);
                float extra=now.extra+count*p.pref-jam*p.jam-(raw==7?p.bump:0.f)
                      -((a==5&&g.kind[g.at[z.a]]==1)?p.shelf:0.f)
                      +transaction*p.wait-(a==4?p.wait:0.f);
                UL hash=y.hash();int w=int(hash)&(cap-1);
                while(table[w].layer==mark&&table[w].key!=hash)w=(w+1)&(cap-1);
                Unique &rec=table[w];
                if(rec.layer==mark){
                    auto &old=closed[rec.index];
                    if(old.count+old.extra>=count+extra+p.pref*(rate(y,p)-.40f*y.n*p.stock))continue;
                }else{rec.layer=mark;rec.key=hash;rec.index=n++;}
                float part=rate(y,p);
                extra+=p.pref*(part-.40f*y.n*p.stock);
                float rank=count+extra+part*r;
                if(last&&left==limit)rank=count+.2f*extra+part*.006f;
                closed[rec.index]=Node{y,extra,rank,short(count),short(idx),UC(a),UC(b)};
            }
        }
        if(n==0)return -1;
        total+=n;
        if(n>width){std::nth_element(closed.begin(),closed.begin()+width,closed.begin()+n,better);n=width;}
        open.resize(n);memcpy(open.data(),closed.data(),n*sizeof(Node));
        for(int i=0;i<n;i++)tree[j*width+i]=Slice{open[i].parent,open[i].a,open[i].b};
    }
    int best=int(std::min_element(open.begin(),open.end(),better)-open.begin());
    out.n=limit;out.score=open[best].count;
    for(int j=limit-1;j>=0;j--){
        auto q=tree[j*width+best];out.a[j]=q.a;out.b[j]=q.b;best=q.parent;
    }
    return total;
}
PUB int search30(const S*in,int n,int style,int width,int depth,int left,const Tuning *p,int*res,UC*plans){
    grid.style=style;
    for(int k=0;k<n;k++){
        Path r{};int used=beam(in[k],width,depth,left,r,p?*p:preset);
        if(used<0)return -1;
        res[k*2]=r.score;res[k*2+1]=used;
        for(int j=0;j<r.n;j++){plans[800*k+2*j]=r.a[j];plans[800*k+2*j+1]=r.b[j];}
    }
    return 0;
}
PUB int roll30(const S*in,int n,int style,int width,int depth,int left,int repl,const Tuning *p,
               const float*noise,int*out,S*states,UC*acts,int*post){
    grid.style=style;
    for(int k=0;k<n;k++){
        S z=in[k];int count=0,calls=0,j=0,bumps=0,extras=0;
        Path r{};
        for(int t=0;t<left;t++){
            int a0=grid.intent(z),b=std::min(a0,4+(a0==5));
            if(noise){
                const float *u=noise+(k*left+t)*2;float e=style==0?.05f:(style==1?.035f:.025f);
                if(a0==6)e+=.15f*(1.f-e);if(a0==7)e+=(style==2?.10f:.25f)*(1.f-e);
                if(u[0]<e)b=int(u[1]*5)%5;
            }
            if(j>=r.n||j>=repl){
                int m=beam(z,width,depth,left-t,r,p?*p:preset);if(m<0)return -1;
                j=0;calls++;extras+=m;
            }
            if(states)states[k*left+t]=z;
            int a=r.a[j];if(acts){acts[2*(k*left+t)]=a;acts[2*(k*left+t)+1]=b;}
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
