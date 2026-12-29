#include "world2.hpp"
using Clock=chrono::steady_clock;
int GOAL,HORIZ,mode=0,delayWindow=0;int ahead=0,initialChef=1;char firstThing,secondThing;
auto begun=Clock::now();
double elapsed(){return chrono::duration<double>(Clock::now()-begun).count();}
// A state is observed immediately after an interaction. The latest cook
// has inventory a. Inventory b and the geometry's pose sets describe the
// other cook. ori is one plus the physical index of the latest cook.
struct St{
    uint16_t g,it;
    uint8_t a,b,p,q,sc,ori,opening=0;
};
struct Hist{int parent;uint16_t t;uint8_t switched_,j;};
struct Candidate{St z;uint8_t p,j;int parent;};
struct Dom{uint16_t r0,r1;uint8_t sc;};
// Process non-decreasing times. A previously reached state dominates if
// its delivery count is at least as large and neither pot is ready later.
// The hash distinguishes individual pot filling levels before cooking.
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
unordered_map<L,Doms,LH> states;
vector<Candidate> buckets[512];
deque<Hist> hist;
int highest;
long long tried,pushed,accepted;
ofstream out;
static inline int partial(int x){return x>20?23-x:3;}

static inline int remaining(int timer,int t){return timer>20?timer:max(timer-t,0);}
static inline int item(St z,int j){return (z.it>>(2*j))&3;}
static inline L sign(St z){
    L k=L(z.g)|(L(z.it)<<16)|(L(z.a)<<32)|(L(z.b)<<34)|(L(z.ori)<<36);
    if(z.p>20)k|=L(z.p-20)<<38;
    if(z.q>20)k|=L(z.q-20)<<40;
    return k|(L(z.opening)<<43);
}
static inline Dom dom(St z,int t){
    return {uint16_t(z.p>20?0:t+z.p),uint16_t(z.q>20?0:t+z.q),z.sc};
}
int nstock[65536][4];

// Restrict the offline search to selected transfer directions. The
// exported routes are witnesses of feasibility, not an optimality proof.
static inline bool OK(int j,int h,int sale){

    int c=pose[j]/4,r=site[j];
    if(m==8||m==2){
      return (h==1||h==2)&&(sale?c%W<W/2:c%W>W/2);
    }
    if(m==3){if(mode==4)return h<=2;if(r==11||r==15)return h<=mode;return h==1;}
    if(m==4){
      if(h==1)return sale?c/W>=2:c/W<2;
      if(h==2)return mode>=2;
      if(h==3)return mode>=3;
    }
    if(m==6){
      if(h==1)return true;
      if(h==2)return mode>=2;
      if(h==3)return mode>=3;
    }
    if(m==9){
        int x=pose[j]/4%9;
        int r=site[j];
        if(h==1&&r%9==3)return x==(sale?2:4);
        if(h==1&&r%9==5)return x==(sale?4:6);

        return false;
    }
    if(m==7){
       int c=pose[j]/4,r=site[j];
       // Extra profiles may stage onions against the upper exterior wall.
       if(r!=31 && r!=40 && r!=49)return h==1;
       if(mode==2 || mode==3){
           if(h==1)return mode==3 && r==31;
           if(h==2)return sale?c%9<4:c%9>=4;
           if(h==3)return r==31&&(sale?c==22:c==32);
           return false;
       }
    }
    return false;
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
// Schedule the next interaction in either physical role. The orientation
// rule below preserves the simulator's ordering at a shared station.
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
            if(m==9){
                int x=pose[j]/4%9;
                if(!h){
                    if(!p&&pose[g.g.a]/4%9==2&&u!='O')continue;
                    if(u=='B'&&mode!=0&&(z.a==2||z.b==2)&&!((z.p<=20&&z.q<=20)||(z.p==21||z.q==21)))continue;
                    if(u=='B'&&mode!=0&&z.p>21&&z.q>21)continue;
                }else if(h==1){
                    if(u=='P'&&pose[j]/4==33&&mode<2)continue;
                    if(!p){
                        int from=pose[g.g.a]/4%9;
                        if(from==1&&x!=2&&pose[j]/4!=31)continue;
                        if(from==4&&u=='W'&&x!=4)continue;
                        if(from==6&&u!='P')continue;
                    }
                }
            }
            int pa=ps[j]?z.q:z.p;
            if(u=='P'){
                if(h==1&&pa<=20)continue;
                if(h==2&&pa>20)continue;
            }else if(u=='W'){
                if(h&&item(z,shelf[j]))continue;
                if(!p&&j==U(g.g.a))continue;
            }
            int k=p*F+j;
            Arc a=g.first[k];
            int ori=p&&z.ori?3-z.ori:z.ori;
            if(a.dt<0)continue;
            if(!a.dt&&site[g.g.a]==r){
                if(ori==1)a=g.pos[k];

            }
            int dt=a.dt;
            if(dt<0)continue;
            if(u=='P'&&h==2&&dt<=pa){
                dt=pa+1;
                a.dest=g.delayed[k][dt]-1;
                ori=p&&z.ori?3-z.ori:z.ori;
            }

            if(p&&z.opening){
                if(u!=secondThing)continue;
                dt=max(dt,1+ahead-t);
                if(dt>E||!g.delayed[k][dt])continue;
            }

            U all=one(dt);
            if(delayWindow>0)all|=g.extra[k][dt]&(one(min(E+1,dt+delayWindow+1))-1);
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
                if(p){swap(v.a,v.b);v.opening=0;}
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
                auto e=states.find(sign(v));
                if(e!=states.end()&&e->second.prune(dom(v,nt),false))continue;
                pushed++;
                buckets[nt].push_back({v,uint8_t(p),uint8_t(j),path});
            }
        }
    }
}

void note(int t){
    size_t count=0;
    for(int i=t;i<=HORIZ;i++)count+=buckets[i].size();
    cerr<<"time "<<t<<" goal "<<highest<<" states "<<states.size()<<" accepted "<<accepted<<" pushed "<<pushed<<" tried "<<tried<<" queued "<<count<<" geometries "<<geo.size()<<" sec "<<elapsed()<<endl;
    if(states.size()>1250000||count>4600000||hist.size()>24000000)exit(3);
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
    assert(m==3);
    U cell[2]={one(indexAt[29]),one(indexAt[32])};
    U face[2]={0,0};
    if(ahead){for(int j=0;j<K;j++)if(pose[j]==129)face[1]=one(j);}
    for(int t=1;t<=8;t++){
        for(int h=0;h<2;h++)EVERY(j,face[h]){
            if(fac[j]!='O'&&fac[j]!='B')continue;
            U b=cell[h^1];
            int k=intern({nearby(b),ready(b),face[h^1],int(j)});
            for(int o=1;o<=2;o++){
                if(initialChef&&o!=(h==0?initialChef:3-initialChef))continue;
                St s={uint16_t(k),0,uint8_t(fac[j]=='O'?1:2),0,23,23,0,uint8_t(o),0};
                buckets[t].push_back({s,0,uint8_t(j),-1});
            }
        }
        for(int h=0;h<2;h++){face[h]=ready(cell[h]);cell[h]=nearby(cell[h]);}
    }
    for(int t=1;t<=HORIZ;t++){
        auto&v=buckets[t];
        if(t%10==0)note(t);
        for(size_t j=0;j<v.size();j++){
            auto e=v[j];auto z=e.z;
            if(states[sign(z)].prune(dom(z,t),true))continue;
            int path=hist.size();
            hist.push_back({e.parent,uint16_t(t),e.p,e.j});
            accepted++;
            if(z.sc>highest){
                highest=z.sc;save(t,path,z);note(t);
                if(z.sc>=GOAL)return;
            }
            expand(path,z,t);
        }
        vector<Candidate>().swap(v);
    }
}
int main(int argc,char**argv){
    if(argc!=9)return 1;
    init();
    GOAL=atoi(argv[1]);HORIZ=atoi(argv[2]);mode=atoi(argv[3]);out.open(argv[4]);
    delayWindow=atoi(argv[5]);
    initialChef=atoi(argv[6]);firstThing=argv[7][0];secondThing=argv[7][1];ahead=atoi(argv[8]);
    report();run();note(HORIZ);
}



