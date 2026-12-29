// Offline finite-state response on the two accessible sides of a shared-pot kitchen.
// A facing is retained exactly whenever interaction can exchange an object.
// All other directions at a location have identical instrumental moves.
#include "peer19.h"
#include "dense19.h"
#include "motion20.h"
#include <chrono>
using namespace std;
constexpr int TT=24*24, L=64;
struct Unit{
    int s,h;
    vector<int> matches;
};
struct Side{
    vector<Unit> states;
    int idx[MAXS][10];
    void build(bool left,bool player){
        // Store each usable facing and a single disengaged pose per location/inventory.
        for(int c:floor_)if((c%W<W/2)==left){
            for(int h:{1,3,5,9}){
                int x=-1,dis=-1;
                for(int a=0;a<4;a++){
                    int s=4*c+a,obj=board[mate[s]];
                    bool useful=(h==1&&(obj==4||obj==6))||((h==3||h==5)&&obj==8)||(h==9&&obj==7);
                    if(player&&obj==2&&(h==3||h==5)){
                        if(dis<0){dis=states.size();states.push_back({s,h,{s}});}
                        else states[dis].matches.push_back(s);
                        idx[s][h]=dis;
                    }else if(useful||x<0){
                        if(!useful)x=states.size();
                        idx[s][h]=states.size();states.push_back({s,h,{s}});
                    }else{
                        states[x].matches.push_back(s);idx[s][h]=x;
                    }
                }
            }
        }
    }
};
Side self,mateunit;
int NX,NY,N,side24,role24,group24,iterations,deadline24;
float gamma24;
string base24;
int index24(const State& z){
    int i=self.idx[z.s[0]][z.h[0]],j=mateunit.idx[z.s[1]][z.h[1]];
    return ((i*NY+j)*24+z.p[0])*24+z.p[1];
}
inline void probability24(const State&z,float*p,int mode){
    float u[6]={};
    if(mode==0){ // greeds
        for(int s:{0,1,2}){
            style=s;
            int b=intent(z);
            if(b<0){u[4]+=.85f;for(int j=0;j<5;j++)u[j]+=.03f;}
            else u[b]+=1.f;
        }
        for(int j=0;j<6;j++)p[j]+=.96f/3.f*u[j]+(j<5?.008f:0.f);
    }else if(mode==1){
        for(int m=0;m<peers;m++)bank[m].sample(z,190,bank[m].tmp,0,u);
        for(int j=0;j<6;j++)p[j]+=.96f/peers*u[j]+(j<5?.008f:0.f);
    }else if(mode==2){
        for(int m=0;m<countpg;m++)pgset[m].sample(z,190,1.0f,u);
        for(int j=0;j<6;j++)p[j]+=.987f/countpg*u[j]+(j<5?.0026f:0.f);
    }else if(mode==3){
        for(int m=0;m<6;m++)actors[m].sample(z,!ownRole,u);
        for(int j=0;j<6;j++)p[j]+=.99f/6.f*u[j]+(j<5?.002f:0.f);
    }else if(mode==4||mode==5){
        float a[6]={},b[6]={},c[6]={};
        probability24(z,a,0); probability24(z,b,1); probability24(z,c,3);
        if(mode==4){for(int j=0;j<6;j++)p[j]+=.15f*a[j]+.55f*b[j]+.30f*c[j];}
        else{for(int j=0;j<6;j++)p[j]+=.70f*a[j]+.25f*b[j]+.05f*c[j];}
    }
}
struct Plan24{
    float prob[6];int succ[6][6];float reward[6];unsigned char act[6],n,m;
};
void make24(const State&z,Plan24&out,float *dist=nullptr){
    float probs[6]={};
    if(!dist) probability24(z,probs,group24);
    else copy(dist,dist+6,probs);
    int actions[6],others[6],k=0,n=0;
    for(int i:{4,5,0,1,2,3}){
        if(i==5&&!valid(z,0,mate[z.s[0]])&&!(board[mate[z.s[0]]]==2&&(z.h[0]==3||z.h[0]==5)))continue;
        if(i<4&&self.idx[nxt[z.s[0]][i]][z.h[0]]==self.idx[z.s[0]][z.h[0]])continue;
        if(i<4){
            bool same=false;
            for(int l=0;l<k;l++)if(actions[l]<4&&self.idx[nxt[z.s[0]][i]][z.h[0]]==self.idx[nxt[z.s[0]][actions[l]]][z.h[0]])same=true;
            if(same)continue;
        }
        actions[k++]=i;
    }
    for(int i:{4,5,0,1,2,3}){
        if(probs[i]<1e-5f)continue;
        // Hold a temporarily unusable item instead of creating remote clutter.
        bool discard=(z.h[1]==3&&max(z.p[0],z.p[1])<=20)||(z.h[1]==5&&min(z.p[0],z.p[1])>20);
        int a=(i==5&&!valid(z,1,mate[z.s[1]])&&!discard)?4:i;
        int s=mateunit.idx[nxt[z.s[1]][a]][z.h[1]];
        int j=0;while(j<n&&!(others[j]==a||(others[j]!=5&&a!=5&&mateunit.idx[nxt[z.s[1]][others[j]]][z.h[1]]==s)))j++;
        if(j==n){others[n]=a;out.prob[n++]=0;}
        out.prob[j]+=probs[i];
    }
    float sum=accumulate(out.prob,out.prob+n,0.f);
    assert(sum>.99f&&sum<1.01f&&k&&n);
    for(int b=0;b<n;b++)out.prob[b]/=sum;
    for(int a=0;a<k;a++){
        out.act[a]=actions[a];out.reward[a]=0;
        for(int b=0;b<n;b++){
            State t=z;
            int r=dyn(t,actions[a],others[b]);
            if(actions[a]==5&&board[mate[z.s[0]]]==2)t.h[0]=1;
            if(others[b]==5&&((z.h[1]==3&&max(z.p[0],z.p[1])<=20)||(z.h[1]==5&&min(z.p[0],z.p[1])>20)))t.h[1]=1;
            out.reward[a]+=r*out.prob[b];
            int key=index24(t);assert(key>=0&&key<N);
            out.succ[a][b]=key;
        }
    }
    out.n=k;out.m=n;
}
void solve24(){
    self.build(side24==0,true);mateunit.build(side24==1,false);
    NX=self.states.size();NY=mateunit.states.size();N=NX*NY*TT;
    cerr<<"layout "<<NX<<" "<<NY<<" "<<N<<" mode "<<group24<<" side "<<side24<<" role "<<role24<<endl;
    auto start=chrono::steady_clock::now();
    auto wall=[&](){return chrono::duration<double>(chrono::steady_clock::now()-start).count();};
    vector<Plan24>nodes(N);vector<float>v(N),w(N);
    vector<unsigned char>act(N,4),prior(N,4);
    int done=0;
    ofstream chance(base24+".prob",ios::binary);
    const char *cached=getenv("PRIOR");
    ifstream from;
    if(cached&&string(cached)!="")from.open(cached,ios::binary);
    bool reuse=from.good()&&from.is_open();
    for(int x=0;x<NX;x++)for(int y=0;y<NY;y++){
        Unit &a=self.states[x],&b=mateunit.states[y];
        State z={0,{(uint16_t)a.s,(uint16_t)b.s},{(uint8_t)a.h,(uint8_t)b.h},{0,0}};
        for(int p=0;p<24;p++)for(int q=0;q<24;q++){
            z.p[0]=p;z.p[1]=q;
            int i=index24(z);assert(i==done++);
            float p24[6]={};
            if(reuse){from.read((char*)p24,sizeof p24);assert(from.good());}
            else probability24(z,p24,group24);
            chance.write((char*)p24,sizeof p24);
            make24(z,nodes[i],p24);
        }
    }
    cerr<<"built "<<wall()<<endl;
    ofstream output(base24+".actions",ios::binary);
    ofstream atlas(base24+".codes",ios::binary);
    atlas.write((char*)&NX,4);atlas.write((char*)&NY,4);
    atlas.write((char*)self.idx,sizeof self.idx);atlas.write((char*)mateunit.idx,sizeof mateunit.idx);
    for(int h=1;h<=iterations;h++){
        int diff=0;
        for(int i=0;i<N;i++){
            const Plan24&z=nodes[i];
            int mx=0;float val=-1;
            for(int a=0;a<z.n;a++){
                const int*next=z.succ[a];float sum=0;
                for(int b=0;b<z.m;b++)sum+=z.prob[b]*v[next[b]];
                float q=z.reward[a]+gamma24*sum+(prior[i]==z.act[a]?2.0e-6f:0.f);
                if(q>val)val=q,mx=a;
            }
            w[i]=val;act[i]=z.act[mx];
            diff+=act[i]!=prior[i];
        }
        if(h<=deadline24||h==iterations)output.write((char*)act.data(),N);
        v.swap(w);prior.swap(act);
        if(h%30==0||h==iterations){
            float mu=0;int n=0;
            for(auto pair:starts){
                auto s=pair.first,q=pair.second;
                if((s/4%W<W/2)!=(side24==0))continue;
                State z={0,{(uint16_t)s,(uint16_t)q},{1,1},{23,23}};
                mu+=v[index24(z)];n++;
            }
            cerr<<h<<" "<<wall()<<" "<<mu/max(n,1)<<" flips "<<diff<<endl;
        }
    }
}
int main(int argc,char**argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    base24=argv[1];side24=atoi(argv[2]);role24=atoi(argv[3]);group24=atoi(argv[4]);iterations=atoi(argv[5]);deadline24=atoi(argv[6]);gamma24=atof(argv[7]);ownRole=role24;
    clearBoard();prepare();cin>>peers;for(int i=0;i<peers;i++)bank[i].load(cin);
    if(group24==2)readpg("atlas.pg");
    if(group24>=3){ifstream f("atlas.nn",ios::binary);f.read((char*)actors,sizeof actors);assert(f.good());}
    solve24();
}

