// An episode keeps a single partner. Predict actions using occupancy under
// persistent partner policies plus two levels of smoothing for novel states.
// This model is an offline training aid. Exported controllers need no identities.
#include <array>
struct CellVisit24{
    std::array<unsigned short,20> occ{};
    inline void note(int j){
        if(occ[j]<60000)occ[j]+=1;
    }
};
struct Roles24{
    CellVisit24 visits;
    unsigned char action[20][6];
};
vector<Roles24> partner;
vector<CellVisit24> holding,local;
int weightsMode=0;
inline int status24(int v){
    return v>20?v-18:v==0?0:v<=7?1:2;
}
inline int history24(const State&z){
    return ((z.s[1]*5+z.h[1]/2)*6+status24(z.p[0]))*6+status24(z.p[1]);
}
inline int coarse24(const State&z){
    int a=z.s[1]/4;
    return ((a*5+z.h[1]/2)*2+(z.p[0]<=20))*2+(z.p[1]<=20);
}
void initial24(){
    assert(0<countpg&&countpg<=20);
    holding.resize(5*4*MAXC*6*6);
    local.resize(MAXC*5*2*2);
    partner.reserve(capacity+16);
}
inline void register24(const State&z,int id,int j){
    partner[id].visits.note(j);
    auto&a=holding[history24(z)];
    if(a.occ[j]<55000)a.note(j);
    auto&b=local[coarse24(z)];
    if(b.occ[j]>=60000)for(auto &q:b.occ)q=(q+1)/2;
    b.note(j);
}
inline float countRoot(float x){
    // Robustify against stationary states repeated hundreds of times.
    return x>8.f?2.8284f+.14f*sqrtf(x-8.f):sqrtf(x);
}
inline void update24(const State&z,float*p,int id){
    auto&r=partner[id];
    const auto&u=r.visits.occ;
    const auto&v=holding[history24(z)].occ;
    const auto&w=local[coarse24(z)].occ;
    float a[20],b[20],c[20];
    float su=0,sv=0,sw=0;
    for(int i=0;i<countpg;i++){
        su+=(a[i]=countRoot(float(u[i])));
        sv+=(b[i]=countRoot(float(v[i])));
        sw+=(c[i]=countRoot(float(w[i])));
    }
    const float inv=1.f/countpg;
    float t1=weightsMode==2?.75f:weightsMode==1?.90f:.81f;
    float wu=t1/(su+(weightsMode==2?.75f:2.45f));
    float wv=.85f*(1.f-wu*su)/(sv+3.3f);
    float ww=.74f*(1.f-wu*su-wv*sv)/(sw+6.4f);
    float uniform=(1.f-wu*su-wv*sv-ww*sw)*inv;
    for(int i=0;i<6;i++)p[i]=0;
    for(int i=0;i<countpg;i++){
        float weight=uniform+wu*a[i]+wv*b[i]+ww*c[i];
        for(int j=0;j<6;j++){
            float k=r.action[i][j];
            p[j]+=weight*(k*k);
        }
    }
    float total=0;for(int j=0;j<6;j++)total+=p[j];
    for(int j=0;j<6;j++)p[j]=p[j]*(1.f-loose)/max(1.e-12f,total)+loose/6.f;
}
void new24(const State&z,float*p){
    int id=partner.size();
    auto&r=partner.emplace_back();
    for(int i=0;i<countpg;i++){
        float pi[6]={};
        pgset[i].sample(z,124,1.02f,pi);
        for(int b=0;b<6;b++)r.action[i][b]=(unsigned char)min(255.f,sqrtf(max(0.f,pi[b]))*255.f+.5f);
    }
    update24(z,p,id);
}
void refresh24(){
    assert(partner.size()==net24.size());
    for(int id=0;id<int(net24.size());id++){
        auto&u=net24[id];update24(u.z,u.p,id);
    }
    for(auto&v:holding)for(auto&x:v.occ)x=x*3/5;
    for(auto&v:local)for(auto&x:v.occ)x=x*3/5;
}
