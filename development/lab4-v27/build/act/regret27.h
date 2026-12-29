// Counterfactual training only. Switch among a small menu of trained policies
// using differences measured on identical prefixes and common random numbers.
#ifdef WITH_PRIMITIVE
#include "short27.h"
#endif
namespace learn27 {
using ShortModel=Policy25<448,80,48,6>;
const int capacity=9;
const int extra=31;
int nopt;
Fn pool[capacity];
ShortModel stepnet;
int kind[capacity];
bool flat=false;
struct State{
    Pace m;
#ifdef WITH_PRIMITIVE
    Vigil primitive;
#endif
    int tick=0,pick=-1;
    void prepare(const World&z,int i){
        m.initialize(z,i);
#ifdef WITH_PRIMITIVE
        if(flat)primitive.initialize(z,i);
#endif
    }
    int move(const World&z,int i,int t,int a,float*dst=nullptr){
        int act=-1;
        if(kind[a]==2){
#ifdef WITH_PRIMITIVE
            float f[480],h[6];
            int d=primitive.features(z,i,t,f,h);assert(d>=0&&d<=448);
            fill(f+d,f+448,0.f);
            act=stepnet.choose(f,h,0.f,true);
            if(dst)dst[18+act]=1.f;
#endif
            return act;
        }
        if(pick>=0)act=m.action(z,i,t,pick,t-tick);
        if(act>=0)return act;
        float f[NIN+32],h[NA];
        int d=m.features(z,i,t,f,h);assert(d<=NIN);
        fill(f+d,f+NIN,0.f);
        pick=pool[a].choose(f,h,0.f,true);
        if(kind[a]&&((m.tail>=3&&m.tail%4==3)||(m.empty>=28&&m.empty%5==3)||(m.memo.blocked>=7&&t%5==0))){
            h[pick]-=100.f;int b=pool[a].choose(f,h,0.f,true);
            if(h[b]>-40.f)pick=b;
        }
        tick=t;
        act=m.action(z,i,t,pick,0);
        if(act<0)act=4;
        if(dst){dst[pick]=1.f;dst[18+act]=1.f;}
        return act;
    }
    void advance(const World&z,int i,int t,int a){
        m.note(z,all[0],i,a,t+1);
#ifdef WITH_PRIMITIVE
        if(flat)primitive.note(z,all[0],i,a,t+1);
#endif
        if(pick>=0 && m.interrupt(z,all[0],i,a,t+1-tick,pick))pick=-1;
    }
};
struct Trial{
    State s;
    World root;
    int i,q,begin;
    float temp,*u;
    int initial(const World&z,int a,float*dst){
        State clone=s;clone.pick=-1;
        int m=clone.move(z,i,begin,a,dst);
        if(dst){
            int p=z.pose[i],other=z.pose[1-i];
            int f=(m<4?adj[p][m]:p)/4;
            dst[24]=(f==other/4);
            dst[25]=(f==adj[other][other%4]/4);
            dst[26]=(f==p/4);
            dst[27]=(f==s.m.past[0]);
            dst[28]=(z.hand[i]==z.hand[1-i]);
            dst[29]=s.m.memo.blocked>=2;
            dst[30]=s.m.empty>29;
        }
        return m;
    }
    void features(float*out){
        float h[NA];State w=s;
        int d=w.m.features(root,i,begin,out,h);assert(d<=NIN);fill(out+d,out+NIN,0.f);
        for(int a=0;a<nopt;a++){
            float*dst=out+NIN+extra*a;
            fill(dst,dst+extra,0.f);
            initial(root,a,dst);
        }
    }
    float play(int a,int end,float*record,int upto,World*next=nullptr,State*mem=nullptr)const{
        all[0]=root;State w=s;w.pick=-1;
        float v=0,order=0,idle=0,crash=0,disc=1.f,blocked=0,dry=0,partial=0;
        for(int t=begin;t<end;t++){
            World z=all[0];B act[2],log[2][NF];
            int y=w.move(z,i,t,a);
            assert(y>=0&&y<6);
            act[i]=y;act[1-i]=peers[q].sample(z,t,temp,1-i,u[t]);
            move24(act,log[0]);
            w.advance(z,i,t,y);
            float gain=log[0][5]+log[1][5];order+=gain;
            blocked+=log[i][8]+log[1-i][8];crash+=log[i][7];
            if(w.m.empty>=28)dry++;
            idle+=w.m.tail>=7;
            v+=disc*(gain-.0019f*log[i][8]-.0010f*log[i][7]-.0008f*log[1-i][8]);
            disc*=.9958f;
            if(t+1==upto&&next){
                *next=all[0];*mem=w;
                partial=v+disc*pairs26::stock(all[0],upto);
            }
        }
        float value=v+disc*pairs26::stock(all[0],end);
        if(record){record[0]=value;record[1]=order;record[2]=partial;record[3]=dry;record[4]=blocked;record[5]=idle;record[6]=crash;}
        return value;
    }
};
}
PUBLIC void models27(int K,const int*mode,const float*nets){
    using namespace learn27;
    assert(K<=capacity);nopt=K;flat=false;
    for(int i=0;i<K;i++){
        kind[i]=mode[i];
        if(mode[i]==2){
#ifdef WITH_PRIMITIVE
            assert(!flat);
            memcpy(&stepnet,nets,sizeof(stepnet));flat=true;nets+=sizeof(stepnet)/sizeof(float);
#else
            assert(0);
#endif
        }else{memcpy(&pool[i],nets,sizeof(Fn));nets+=sizeof(Fn)/sizeof(float);}
    }
}
PUBLIC int collect27(int seed,int batches,int segments,int horizon,const int*init,const int*partner,const float*temps,float*in,float*score,int*meta){
    using namespace learn27;
    n=1;rg.seed(seed);int used=0;
    for(int b=0;b<batches;b++){
        reset24(init+2*b);float noise[400];
        for(float&v:noise)v=rand25();
        int i=b%2,q=partner[b],t=0;
        State mem{};mem.prepare(all[0],i);
        Trial round{mem,all[0],i,q,0,temps[b],noise};
        int first=10+rg()%21;
        int cold=rg()%nopt;
        World w{};State m{};
        round.play(cold,first,nullptr,first,&w,&m);
        round.s=m;round.root=w;t=first;
        for(int s=0;s<segments;s++){
            int up=s+1==segments?400:min(395,max(t+6,first+(365-first)*(s+1)/(segments-1)+int(rg()%19)-9));
            if(s==segments-2)up=min(up,380);
            round.begin=t;
            int stop=min(400,max(up,t+horizon+int(rg()%23)-11));
            auto x=in+size_t(used)*(NIN+nopt*extra);
            round.features(x);
            int *head=meta+6*used;
            head[0]=b;head[1]=q;head[2]=i;head[3]=t;head[4]=up;head[5]=stop;
            World branch[capacity];State ps[capacity];
            float best=-1.e10f;int choose=cold;
            for(int a=0;a<nopt;a++){
                float*g=score+(size_t(used)*nopt+a)*7;
                float value=round.play(a,stop,g,up,branch+a,ps+a);
                if(value>best){best=value;choose=a;}
            }
            float p=rand25();if(p<.4f)choose=cold;else if(p<.86f)choose=rg()%nopt;
            round.root=branch[choose];round.s=ps[choose];t=up;
            used++;if(t>=396&&s+1<segments)return -1;
        }
    }
    return used;
}

