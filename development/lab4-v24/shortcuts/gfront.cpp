#include "delay.hpp"
using Clock=chrono::steady_clock;
int GOAL,HORIZ,mode=0,beam=0;
auto begun=Clock::now();
double elapsed(){return chrono::duration<double>(Clock::now()-begun).count();}
struct St{
    uint16_t g,it;
    uint8_t a,b,p,q,sc,ori,gate=0;
};
struct Hist{int parent;uint16_t t;uint8_t switched_,j;};
struct Candidate{St z;uint8_t p,j;int parent;};
struct Dom{uint16_t r0,r1;uint8_t sc;};
struct Doms{
    vector<Dom>v;
    bool prune(Dom x,bool add){
        for(auto t:v)if(t.sc>=x.sc&&t.r0<=x.r0&&t.r1<=x.r1)return true;
        if(!add)return false;
        int k=0;
        for(auto t:v)if(t.sc>x.sc||t.r0<x.r0||t.r1<x.r1)v[k++]=t;
        v.resize(k);v.push_back(x);return false;
    }
};
struct LH{
    size_t operator()(L x)const{
        x ^= x>>30;x*=0xbf58476d1ce4e5b9ULL;x ^= x>>27;x*=0x94d049bb133111ebULL;return x^(x>>31);
    }
};
#include "fastmap.h"
int shelfMode=0, limit=2, method=0;
vector<Candidate> buckets[512];
deque<Hist> hist;
int highest;
long long tried,pushed,accepted;
ofstream out;
static inline int partial(int x){return x>20?23-x:3;}
static inline int held(int h,int v){return h==v;}
static inline int remaining(int timer,int t){return timer>20?timer:max(timer-t,0);}
static inline int item(St z,int j){return (z.it>>(2*j))&3;}
static inline L sign(St z){
    L k=L(z.g)|(L(z.it)<<16)|(L(z.a)<<32)|(L(z.b)<<34)|(L(z.ori)<<36);
    if(z.p>20)k|=L(z.p-20)<<38;
    if(z.q>20)k|=L(z.q-20)<<40;
    return k|(L(z.gate)<<44);
}
static inline Dom dom(St z,int t){
    return {uint16_t(z.p>20?0:t+z.p),uint16_t(z.q>20?0:t+z.q),z.sc};
}
int nstock[65536][4];
int hmode=0;
static inline bool OK(int j,int h,int sale){
    if(m==7){
       int c=pose[j]/4,r=site[j];
       if(r!=31&&r!=40&&r!=49)return (shelfMode>>(h-1))&1;
       if(mode>=20){
          if(h==1)return (mode&1)&&r==31;
          if(h==2)return (mode&2)||(sale?c%9<4:c%9>=4);
          if(h==3)return (mode&4)?(sale?c%9>=4:c%9>=4):r==31&&(sale?c==22:c==32);
       }
       if(mode>=10){
          if(h==1)return (mode&1)&&(sale?c%9<=4:c%9>=4);
          if(h==2)return (mode&4)||(sale?c%9<4:c%9>=4);
          if(h==3)return (mode&2)?(sale?c%9>=4:c%9>=4):r==31&&(sale?c==22:c==32);
       }
       if(mode==0){
           if(r==31&&h==2)return sale?c==30:c==32;
           if(r==31&&h==3)return sale?c==22:c==32;
           if(r==49&&h==2)return sale?c==48:c==50;
           return false;
       }
       if(mode==1){
           if(r==31&&h==2)return sale?c==30:c!=30;
           if(r==31&&h==3)return sale?c==22:c==32;
           if(r==49&&h==2)return sale?c==48:c==50;
           if(r==40&&h==2)return sale?c==39:c==41;
           return false;
       }
       if(mode==2){
           if(h==1)return false;
           if(h==2)return sale?c%9<4:c%9>=4;
           if(h==3)return r==31&&(sale?c==22:c==32);
           return false;
       }
       if(mode==3&&h==1)return false;
    }
    if(m==1){
        int c=pose[j]/4;
        if(mode==0)return h==1&&(sale?c==17:c==7);
        if(mode==1)return h!=3&&(sale?(c==17||c==11):c==7||c==13);
        if(mode==2&&h==1)return sale?c!=7:c!=17;
    }
    return true;
}
U takeMask[4],putMask[4];
U handMask[4];
bool possible(St z,int h,int t){
    int tot=z.sc+nstock[z.it][3]+(z.a==3)+(z.b==3);
    if(h==1&&3*tot+partial(z.p)+partial(z.q)+(z.a==1)+(z.b==1)+nstock[z.it][1]>=3*GOAL)return false;
    if(h==2&&tot+(z.a==2)+(z.b==2)+nstock[z.it][2]>=GOAL)return false;
    if(h==1&&t+22>HORIZ)return false;
    if(h==2&&t+3>HORIZ)return false;
    return true;
}
void save(int t,int path,St z){
    vector<Hist>a;
    for(;path>=0;path=hist[path].parent)a.push_back(hist[path]);
    reverse(a.begin(),a.end());
    int flip=z.ori-1;
    if(flip>=0)for(auto &v:a)flip^=v.switched_;
    out<<int(z.sc)<<" "<<t<<" "<<flip<<" ";
    int who=0;
    for(auto &v:a){
        who^=v.switched_;out<<v.t<<","<<who<<","<<pose[v.j]<<" ";
    }
    out<<endl;
}
void expand(int path,St z,int t){
    auto &g=geo[expandGeometry(z.g)];
    for(int p=0;p<2;p++){
        int h=p?z.b:z.a;
        U options=handMask[h];
        if(!h){
            if(!possible(z,1,t))options&=~issue['O'];
            if(!possible(z,2,t))options&=~issue['B'];
            for(int s=0;s<NS;s++)if(item(z,s)){
                int v=item(z,s);
                options|=takeMask[v]&canOrder[s];
            }
        }
        EVERY(j,options){
            int r=site[j];
            int u=fac[j];
            int pa=ps[j]?z.q:z.p;
            if(u=='P'){
                if(h==1&&pa<=20)continue;
                if(h==2&&pa>20)continue;
            }else if(u=='W'){
                if(h&&item(z,shelf[j]))continue;
                if(h&&NS-nstock[z.it][0]>=limit)continue;
                if(!p&&j==U(g.g.a))continue;
            }
            int k=p*F+j;
            Arc a=g.first[k];
            int ori=p&&z.ori?3-z.ori:z.ori;
            if(a.dt<0)continue;
            if(!a.dt&&site[g.g.a]==r){
                if(ori==1||hmode==2)a=g.pos[k];
                else if(!ori&&hmode==0)ori=2;
            }
            int dt=a.dt;
            if(dt<0)continue;
            if(u=='P'&&h==2&&dt<=pa){
                dt=pa+1;
                a.dest=g.delayed[k][dt]-1;
                ori=p&&z.ori?3-z.ori:z.ori;
            }
            
            if(p&&z.gate){
                if(u!=(z.gate>31?'B':'O'))continue;
                dt=max(dt,(z.gate&31)-t);
                if(dt>E||!g.delayed[k][dt])continue;
            }
            int earliest=dt;
            U all=one(dt);
            if(beam>0)all|=g.extra[k][dt]&(one(min(E+1,dt+beam+1))-1);
            EVERY(tt,all){
            dt=tt;
            a.dest=g.delayed[k][dt]-1;
            if(a.dest<0)continue;
            if(dt)ori=p&&z.ori?3-z.ori:z.ori;
            int nt=t+dt;
            if(nt>HORIZ)continue;
            St v=z;
            v.p=remaining(z.p,dt);v.q=remaining(z.q,dt);
            v.g=a.dest;v.ori=ori;
            if(p){swap(v.a,v.b);v.gate=0;}
            if(u=='O'){v.a=1;}
            if(u=='B'){v.a=2;}
            if(u=='P'){
                auto&b=ps[j]?v.q:v.p;
                if(h==1){if(--b==20)b=19;v.a=0;}
                else {b=23;v.a=3;}
            }
            if(u=='X'){v.sc++;v.a=0;}
            if(u=='W'){
                if(h){
                    v.it|=h<<(2*shelf[j]);v.a=0;
                }else{
                    v.a=item(z,shelf[j]);v.it^=v.a<<(2*shelf[j]);
                }
            }
            tried++;
            if(prune(sign(v),dom(v,nt),false))continue;
            pushed++;
            buckets[nt].push_back({v,uint8_t(p),uint8_t(j),path});
            }
        }
    }
}
int last;
void note(int t){
    size_t count=0;
    for(int i=t;i<=HORIZ;i++)count+=buckets[i].size();
    cerr<<"time "<<t<<" goal "<<highest<<" states "<<used<<" accepted "<<accepted<<" side "<<rest.size()<<" pushed "<<pushed<<" tried "<<tried<<" queued "<<count<<" geometries "<<geo.size()<<" sec "<<elapsed()<<endl;
    if(used>=3300000||rest.size()>16000000||count>7700000||hist.size()>37000000)exit(3);
}

void compress(int t){
    if(hist.size()<8000000)return;
    vector<int> remap(hist.size(),-1);
    for(int i=t;i<=HORIZ;i++)for(auto &e:buckets[i])if(e.parent>=0)remap[e.parent]=0;
    for(int i=int(hist.size())-1;i>=0;i--)if(remap[i]>=0&&hist[i].parent>=0)remap[hist[i].parent]=0;
    int j=0;
    for(int i=0;i<int(hist.size());i++)if(remap[i]>=0){
        auto a=hist[i];if(a.parent>=0)a.parent=remap[a.parent];
        hist[j]=a;remap[i]=j++;
    }
    hist.resize(j);
    for(int i=t;i<=HORIZ;i++)for(auto &e:buckets[i])if(e.parent>=0)e.parent=remap[e.parent];
    cerr<<"compact "<<remap.size()<<" -> "<<j<<endl;
}
void run(){
    for(int j=0;j<K;j++)if(fac[j]=='W'){
        canOrder[shelf[j]]|=one(j);
        for(int h=1;h<=3;h++){
            if(OK(j,h,0))takeMask[h]|=one(j);
            if(OK(j,h,1))putMask[h]|=one(j);
        }
    }
    for(int i=0;i<(1<<(2*NS));i++)for(int j=0;j<NS;j++)nstock[i][(i>>(2*j))&3]++;
    handMask[0]=issue['O']|issue['B'];
    handMask[1]=issue['P']|putMask[1];
    handMask[2]=issue['P']|putMask[2];
    handMask[3]=issue['X']|putMask[3];

    int nPatterns=0;cin>>nPatterns;
    vector<array<int,4>>patterns(nPatterns);
    for(auto&ord:patterns)for(auto&v:ord)cin>>v;
    for(auto &ord:patterns)for(int p=0;p<2;p++){
        for(int j=0;j<K;j++)if(pose[j]==ord[p]){
            int tg=ord[2+1-p]+1+(ord[1-p]==187?32:0);
            int t=ord[2+p]+1;
            St s={uint16_t(freeInitial(j)),0,uint8_t(fac[j]=='O'?1:2),0,23,23,0,uint8_t(p+1),uint8_t(tg)};
            buckets[t].push_back({s,0,uint8_t(j),-1});
        }
    }
    for(int t=1;t<=HORIZ;t++){
        compress(t);auto&v=buckets[t];
        if(t%10==0)note(t);
        for(size_t j=0;j<v.size();j++){
            auto e=v[j];auto z=e.z;
            here=t;
            if(prune(sign(z),dom(z,t),true))continue;
            int path=hist.size();
            if(method)hist.push_back({e.parent,uint16_t(t),e.p,e.j});
            accepted++;
            if(z.sc>highest){
                highest=z.sc;if(method)save(t,path,z);out<<"";cout<<int(z.sc)<<"@"<<t<<" "<<flush;note(t);
                if(z.sc>=GOAL)return;
            }
            expand(path,z,t);
        }
        vector<Candidate>().swap(v);
    }
}
int main(int argc,char**argv){
    init();
    GOAL=atoi(argv[1]);HORIZ=atoi(argv[2]);mode=atoi(argv[3]);hmode=atoi(argv[4]);out.open(argv[5]);
    if(argc>=7)beam=atoi(argv[6]);
    shelfMode=atoi(argv[7]);limit=atoi(argv[8]);method=atoi(argv[9]);report();run();note(HORIZ);
}
