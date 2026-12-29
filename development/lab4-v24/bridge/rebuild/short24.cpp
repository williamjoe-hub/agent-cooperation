// Response on the small handoff board with three shared shelves and both pots
// reachable from the upper tile. Enumerates reachable states rather than maps.
#include "peer22.h"
#include <chrono>
#include <cassert>
using namespace std;
constexpr int TIMER=24*24, SHELVES=27;
struct Pose{int s,h;};
struct Area{
    vector<Pose> all;
    int idx[MAXS][10];
    void init(bool cook){
        for(int c:floor_)if(bool(feeder[4*c])!=cook){
            for(int h:{1,3,5,9}){
                if(h==9&&!cook)continue;
                int rem=-1;
                for(int a=0;a<4;a++){
                    int s=c*4+a,p=mate[s],obj=board[p];
                    bool different=cook?((h==1&&useful[p])||(h==9&&obj==7)||((h==3||h==5)&&obj==8)):
                        (h==1?(obj==6||obj==4):useful[p]);
                    if(different||rem<0){
                        idx[s][h]=all.size();
                        if(!different)rem=all.size();
                        all.push_back({s,h});
                    }else idx[s][h]=rem;
                }
            }
        }
    }
};
Area us24,peer24;
int X24,Y24,n24,g24;
float alpha24,noise24;
inline int asid(const State& z){
    int a=us24.idx[z.s[0]][z.h[0]],b=peer24.idx[z.s[1]][z.h[1]];
    int m=get(z.items,7)/2+3*(get(z.items,12)/2)+9*(get(z.items,17)/2);
    return (((a*Y24+b)*SHELVES+m)*24+z.p[0])*24+z.p[1];
}
State parse24(int id){
    State z{};z.p[1]=id%24;id/=24;z.p[0]=id%24;id/=24;
    for(int s:{7,12,17}){if(id%3)putItem(z.items,s,1+2*(id%3));id/=3;}
    Pose a=us24.all[id/Y24],b=peer24.all[id%Y24];
    z.s[0]=a.s;z.s[1]=b.s;z.h[0]=a.h;z.h[1]=b.h;return z;
}
void prior24(const State&z,float*p){
    if(alpha24>0){
        float u[6]={};
        for(int j=0;j<peers;j++)bank[j].sample(z,146,bank[j].tmp,0,u);
        for(int b=0;b<6;b++)p[b]+=alpha24*u[b]/peers;
    }
    if(alpha24<1){
        for(int j=0;j<3;j++){
            style=j;int a=intent(z);
            if(a<0)a=4;
            p[a]+=(1.f-alpha24)/3;
        }
    }
    for(int j=0;j<6;j++)p[j]=p[j]*(1-noise24)+(j<5?noise24*.2f:0.f);
}
inline int ours24(const State&z,int* a){
    int n=0,s=z.s[0],h=z.h[0],p=mate[s];
    if(h==9){a[0]=firstStep[23][s];return 1;}
    if(h==3||h==5){
        int prev=-1;
        for(int j=0;j<2;j++)if((z.p[j]>20)==(h==3)){
            int t=firstStep[pots[j]][s];
            if(t==5&&h==5&&z.p[j])t=4;
            if(t!=prev)a[n++]=t;
            prev=t;
        }
        if(n==0){a[0]=4;return 1;}
        return n;
    }
    bool free=max(z.p[0],z.p[1])>20,busy=min(z.p[0],z.p[1])<=20;
    if(useful[p]){
        int it=get(z.items,p);
        if(ownRole==1&&it==1&&mate[z.s[1]]==p)it=z.h[1];
        if((it==3&&free)||(it==5&&busy))a[n++]=5;
    }else a[n++]=3;
    for(int b:{0,1})if(nxt[s][b]/4!=s/4)a[n++]=b;
    a[n++]=4;
    return n;
}
struct ActionNode24{
    int state,head;
    float prob[6];
    unsigned char actions[5],count,terms,reward;
};
vector<ActionNode24> node24;
vector<int> inv24,succ24;
int add24(const State&z){
    int id=asid(z);
    assert(id>=0&&id<n24);
    if(inv24[id]<0){
        if(node24.size()>=node24.capacity()){cerr<<"state bound exceeded"<<endl;exit(1);}
        inv24[id]=node24.size();ActionNode24 u{};u.state=id;node24.push_back(u);
    }
    return inv24[id];
}
void explore24(ActionNode24&u){
    auto z=parse24(u.state);
    assert(asid(z)==u.state);
    int actions[6],b[6],m=0;
    int n=ours24(z,actions);assert(n>0&&n<=5);
    float p[6]={};
    prior24(z,p);
    int s=z.s[1],h=z.h[1],obj=board[mate[s]];
    for(int j:{4,5,0,1,2,3}){
        if(p[j]<.002f)continue;
        int a=j;
        if(a==5){
            bool interact=h==1?(obj==4||obj==6):useful[mate[s]];
            if(!interact)a=4;
        }
        int r=0;
        while(r<m && !(b[r]==a||(a!=5&&b[r]!=5&&peer24.idx[nxt[s][a]][h]==peer24.idx[nxt[s][b[r]]][h])))r++;
        if(r==m){b[m++]=a;u.prob[r]=0.f;}
        u.prob[r]+=p[j];
    }
    float mass=accumulate(u.prob,u.prob+m,0.f);
    assert(mass>.985f&&mass<1.01f);
    for(int j=0;j<m;j++)u.prob[j]/=mass;
    u.count=n;u.terms=m;u.head=succ24.size();u.reward=0;
    if(succ24.size()+n*m>succ24.capacity()){cerr<<"edges bound exceeded "<<node24.size()<<endl;exit(1);}
    for(int j=0;j<n;j++){
        u.actions[j]=actions[j];
        for(int k=0;k<m;k++){
            State t=z;
            int r=dyn(t,actions[j],b[k]);
            if(r)u.reward=1;
            succ24.push_back(add24(t));
        }
    }
}
int main(int argc,char**argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    string file=argv[1];ownRole=atoi(argv[2]);alpha24=atof(argv[3]);noise24=atof(argv[4]);
    int iterations=atoi(argv[5]),horizon=atoi(argv[6]);float gamma=atof(argv[7]);
    tab.clear();tab.shrink_to_fit();seen.clear();seen.shrink_to_fit();clearBoard();prepare();
    memset(useful,0,sizeof useful);for(int p:{7,12,17})useful[p]=true;
    cin>>peers;for(int j=0;j<peers;j++)bank[j].load(cin);
    us24.init(true);peer24.init(false);X24=us24.all.size();Y24=peer24.all.size();
    n24=X24*Y24*SHELVES*TIMER;
    cerr<<"poses "<<X24<<" "<<Y24<<" full "<<n24<<" role "<<ownRole<<" prior "<<alpha24<<endl;
    inv24.assign(n24,-1);node24.reserve(3000000);succ24.reserve(24000000);
    int nd;cin>>nd;assert(cin&&nd>0);
    for(int j=0;j<nd;j++){
        int a,b,h,g,u,v;cin>>a>>b>>h>>g>>u>>v;
        State z{};z.s[0]=a;z.s[1]=b;z.h[0]=h;z.h[1]=g;z.p[0]=u;z.p[1]=v;
        for(int p:{7,12,17}){int obj;cin>>obj;if(obj>1)putItem(z.items,p,obj);}
        add24(z);
    }
    auto start=chrono::steady_clock::now();
    auto elapsed=[&](){return chrono::duration<double>(chrono::steady_clock::now()-start).count();};
    cerr<<"demos "<<node24.size()<<endl;
    for(size_t j=0;j<node24.size();j++){
        explore24(node24[j]);
        if(j%250000==249999)cerr<<"expanded "<<j<<" nodes "<<node24.size()<<" edges "<<succ24.size()<<" seconds "<<elapsed()<<endl;
    }
    cerr<<"total "<<node24.size()<<" "<<succ24.size()<<" "<<elapsed()<<endl;
    ofstream codes(file+".codes",ios::binary);
    codes.write((char*)&X24,4);codes.write((char*)&Y24,4);
    codes.write((char*)us24.idx,sizeof us24.idx);codes.write((char*)peer24.idx,sizeof peer24.idx);
    for(auto&u:node24)codes.write((char*)&u.state,4);
    codes.close();
    vector<float>a(node24.size(),0),b(a);
    vector<uint8_t>actions(node24.size(),4);
    ofstream policy(file+".actions",ios::binary);
    for(int it=1;it<=iterations;it++){
        int changed=0;
        for(int j=0;j<int(node24.size());j++){
            auto&u=node24[j];int pos=u.head;float val=-10;int act=-1;
            for(int k=0;k<u.count;k++){
                float q=0;
                for(int l=0;l<u.terms;l++)q+=u.prob[l]*a[succ24[pos++]];
                q=u.reward+gamma*q+(u.actions[k]==actions[j]?0.000002f:0);
                if(q>val)val=q,act=u.actions[k];
            }
            b[j]=val;changed+=actions[j]!=act;actions[j]=act;
        }
        a.swap(b);
        if(it<=horizon||it==iterations)policy.write((char*)actions.data(),actions.size());
        if(it%40==0||it==iterations)cerr<<"it "<<it<<" first "<<a[0]<<" changed "<<changed<<" wall "<<elapsed()<<endl;
    }
}
