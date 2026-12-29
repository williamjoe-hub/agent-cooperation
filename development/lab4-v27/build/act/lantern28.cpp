// Route features of the stations relative to both actors. Only connected terrain.
#define NIN CORE_IN
#define NA CORE_COUNT
#define roll25 local_roll26
#define trace25 local_trace26
#define live local_live26
#define pick local_pick26
#define begin25 local_begin26
#define Fn BaseFn26
#include "schoolcanto25.cpp"
#undef Fn
#undef begin25
#undef pick
#undef live
#undef trace25
#undef roll25
#undef NIN
#undef NA
constexpr int BASE27=640,NIN=768,NA=18;
inline int eta26(int p,int a,int b){return paths(p)[a].d+paths(paths(p)[a].end)[b].d;}
struct Roam:Canto{
    int oldpos[2]={-1,-1},bounce[2]={},narrow=0;
    int slow=0,charge=0,deliver=0;
    void note(const World&x,const World&z,int i,int a,int t){
        Canto::note(x,z,i,a,t);
        for(int b=0;b<2;b++){
            int j=i^b,u=x.pose[j]/4,v=z.pose[j]/4;
            bounce[b]=(oldpos[b]==v&&v!=u)?min(12,bounce[b]+3):max(0,bounce[b]-1);
            oldpos[b]=u;
        }
        slow=(min(z.stage[0],z.stage[1])==0?slow+1:0);
        charge=min(120,charge+1);deliver=min(120,deliver+1);
        for(int j=0;j<2;j++){
            if(z.hand[j]==9&&x.hand[j]==5)charge=0;
            int c=x.pose[j]/4+offset[x.pose[j]%4];
            if(x.hand[j]==9&&z.hand[j]==1&&board[c]==7)deliver=0;
        }
        narrow=(edgecount(z.pose[i]/4)<=2?narrow+1:0);
    }
    int features(const World&z,int i,int t,float*f,float*h){
        int used=Canto::features(z,i,t,f,h);
        fill(f+used,f+336,0.f);used=336;
        auto add=[&](float x){f[used++]=x;};
        int j=1-i,s=z.pose[i],q=z.pose[j],a=s/4,b=q/4,h0=z.hand[i],h1=z.hand[j];
        int o=food[0],p=dish[0],x=pass[0];
        int cells[5]={o,p,x,design[0],design[1]};
        int hot=min(z.stage[0],z.stage[1]),cold=max(z.stage[0],z.stage[1]);
        int nearcost=100,due=100,resolve=0;
        int ask=(h1==1?(hot<=10&&h0!=5?1:0):h1==9?2:h1==3?(z.stage[1]>20&&(z.stage[0]<=20||z.stage[1]<z.stage[0])?4:3):(z.stage[1]<z.stage[0]?4:3));
        auto own=paths(s),r=paths(q),avoid=paths(s,b),other=paths(q,a);
        int front=adj[q][r[cells[ask]].first]/4;
        int cost[2],cycle[2],minserve=100,best=100;
        for(int n=0;n<2;n++){
            int c=design[n],timer=z.stage[n];
            int touch=paths(own[o].end)[c].end;
            int grab=paths(own[p].end)[c].end;
            int from=paths(own[o].end)[c].d,back=paths(touch)[o].d;
            int plate=paths(own[p].end)[c].d,goal=paths(grab)[x].d;
            cost[n]=from+back;cycle[n]=cost[n]*3+plate+goal;
            minserve=min(plate+goal,minserve);best=min(cycle[n],best);
            int pick=eta26(s,p,c),grab2=eta26(q,p,c);
            int food0=eta26(s,o,c),food1=eta26(q,o,c);
            int left=max(0,timer-20),ownload=h0==3?own[c].d:food0,peerload=h1==3?r[c].d:food1;
            int mine=h0==5?own[c].d:pick,theirs=h1==5?r[c].d:grab2;
            int serve=max(timer+1,mine)+goal;
            if(timer<=20)due=min(serve,due);
            else nearcost=min(ownload+(left-1)*cost[n]+goal+20,nearcost);
            // 25 per pot
            add(from*.075f);add(back*.075f);add(plate*.075f);add(goal*.075f);
            add(cost[n]*.04f);add(cycle[n]*.014f);
            add(pick*.047f);add(grab2*.047f);add(food0*.047f);add(food1*.047f);
            add(ownload<peerload);add(mine<theirs);add(mine<=timer+1);add(theirs<=timer+1);
            add(min(16,max(-16,mine-timer))*.06f);add(min(16,max(-16,theirs-timer))*.06f);
            add(min(16,max(-16,ownload-peerload))*.06f);add(min(16,max(-16,mine-theirs))*.06f);
            add(h0==3&&left==1);add(h1==3&&left==1);add(h0==5&&timer<=6);add(h1==5&&timer<=6);
            add(timer<=20&&serve<=400-t);add(timer>20&&ownload+(left-1)*cost[n]+goal+20<=400-t);add(timer==0);
        }
        for(int n=0;n<5;n++){
            int c=cells[n],u=own[c].first,v=r[c].first,me=adj[s][u]/4,you=adj[q][v]/4;
            bool lim=avoid[c].d>=90;
            add(lim);add(other[c].d>=90);add(min(8,avoid[c].d-own[c].d)*.12f);add(min(8,other[c].d-r[c].d)*.12f);
            add(own[c].end/4==r[c].end/4);add(me==b);add(you==a);add(me==you);add(me==front);add(ask==n);
            add(edgecount(own[c].end/4)*.25f);add(edgecount(r[c].end/4)*.25f);
            if(you==a&&n==ask)resolve=1;
            if(n>=3&&h[n]>-10){
                int ix=n-3;
                if(h0==3)h[n]+=.056f*(best-cycle[ix]);
                if(h0==5)h[n]+=.093f*(minserve-paths(own[p].end)[c].d-paths(paths(own[p].end)[c].end)[x].d);
            }
        }
        // 20 directional features
        for(int u=0;u<4;u++){
            int v=adj[s][u]/4;
            add(v==front);add(v==oldpos[0]);add(v==oldpos[1]);add(edgecount(v)>2);add(edgecount(v)==1);
            if(h[14+u]>-20){
                if(edgecount(v)>2&&resolve)h[14+u]+=.56f;
                if(v==front)h[14+u]-=.54f;
            }
        }
        add(resolve);add(float(cost[0]-cost[1])*.06f);add(float(cycle[0]-cycle[1])*.023f);
        add(bounce[0]*.08f);add(bounce[1]*.08f);add(min(20,narrow)*.05f);add(min(20,slow)*.05f);
        add(charge*.012f);add(deliver*.012f);add(deliver>=48);add(onTime(nearcost,400-t));add(onTime(due,400-t));
        add(due<nearcost);add(edgecount(a)<=2&&edgecount(b)<=2);
        return used;
    }
    static bool onTime(int d,int h){return d<100&&d<=h;}
};

// Selected shared counters and nearest branch outside the contested corridor.
static int depotProps[4][12],exitPaths[MAXF][MAXF][8];
PUBLIC void detour27(int size,const int*p,const int*way){
    ntop=size;
    for(int v=0;v<size;v++){
        tops[v]=*p++;
        for(int d=0;d<12;d++)depotProps[v][d]=*p++;
    }
    for(int u=0;u<length;u++)for(int v=0;v<length;v++)for(int d=0;d<8;d++)exitPaths[u][v][d]=*way++;
}
struct Transit:Roam{
    int visits[2][4]={},gifts[2][4]={},misses[2]={};
    float progress[2][5]={};
    void note(const World&x,const World&z,int i,int a,int t){
        int cells[]={food[0],dish[0],pass[0],design[0],design[1]};
        for(int b=0;b<2;b++){
            int j=i^b,s=x.pose[j],q=z.pose[j],v=x.hand[j],w=z.hand[j];
            misses[b]=(w!=v?0:misses[b]+1);
            if(v!=w){
                int c=s/4+offset[s%4];
                for(int n=0;n<ntop;n++)if(c==tops[n]){
                    if(v==1)visits[b][n]++;
                    else gifts[b][n]++;
                }
            }
            for(int n=0;n<5;n++){
                int c=cells[n];
                int d=gym26.dist[s][c]-gym26.dist[q][c];
                progress[b][n]=(v!=w?0.f:.78f*progress[b][n]+clamp(d,-1,1));
            }
        }
        Roam::note(x,z,i,a,t);
    }
    int chosen[8]={};
    int features(const World&z,int i,int t,float*f,float*h){
        int n=Roam::features(z,i,t,f,h);
        assert(n<=480);fill(f+n,f+NIN,0.f);n=480;
        auto add=[&](float x){f[n++]=x;};
        int s=z.pose[i],q=z.pose[1-i],x=s/4,y=q/4;
        auto d=paths(s),r=paths(q);
        for(int a=0;a<4;a++){
            if(a>=ntop){n+=25;continue;}
            int c=tops[a];
            for(int j=0;j<12;j+=3){
                auto props=depotProps[a]+j;
                add(clamp(props[0],-8,8)*.12f);add(props[1]*.067f);add(props[2]*.067f);
            }
            for(int b=0;b<2;b++){
                int u=visits[b][a],v=gifts[b][a];
                add(u>0);add(v>0);add(min(3,u)*.32f);add(min(3,v)*.32f);
            }
            add(d[c].end/4!=r[c].end/4);add(d[c].d<=2);add(r[c].d<=2);add(d[c].d<=r[c].d);add(paths(s,y)[c].d>=90);
        }
        for(auto& row:progress)for(float p:row){add(.21f*p);add(p>1.45f);add(p<-.7f);}
        memcpy(chosen,exitPaths[x][y],sizeof(chosen));
        int len=chosen[0];
        if(len)h[1]=(memo.blocked?-.78f:memo.jam||bounce[0]>=3?-2.32f:-4.65f)-len*.11f;
        add(len>0);add(len*.14f);add(memo.jam>0);add(bounce[0]>=5);add(bounce[1]>=5);
        add(min(42,misses[0])*.023f);add(min(42,misses[1])*.023f);
        for(int u=0;u<4;u++){
            int c=adj[s][u]/4;
            add(len&&chosen[1]==u);add(c!=x&&c!=y&&edgecount(c)>=3);add(c==adj[q][q%4]/4);add(c!=x&&c==oldpos[0]);
        }
        return n;
    }
    int action(const World&z,int i,int t,int op,int span){
        if(op==1)return span<chosen[0]?chosen[1+span]:-1;
        return Roam::action(z,i,t,op,span);
    }
};

// Learn the short-horizon behavior of an independent cook from public transitions.
// No access to their action id at test time. Label collection is training only.
constexpr int HEADS27=12;
constexpr int caps27[]={6,10,4,4,4,7,7,9,9,8,6,6};
struct Prospect27{
    float A[NIN][80],a[80],B[80][48],b[48],C[48][80],c[80];
    void infer(float*x)const{
        float m[80],u[48],v[80];
        memcpy(m,a,sizeof a);memcpy(u,b,sizeof b);memcpy(v,c,sizeof c);
        for(int j=0;j<NIN;j++)if(x[j])for(int k=0;k<80;k++)m[k]+=x[j]*A[j][k];
        for(int j=0;j<80;j++){float s=tanhf(m[j]);for(int k=0;k<48;k++)u[k]+=s*B[j][k];}
        for(int j=0;j<48;j++){
            float s=tanhf(u[j]);x[BASE27+j]=s*.53f;
            for(int k=0;k<80;k++)v[k]+=s*C[j][k];
        }
        int k=0;
        for(int count:caps27){
            float z=*max_element(v+k,v+k+count);float sum=0.f;
            for(int j=k;j<k+count;j++){v[j]=expf(v[j]-z);sum+=v[j];}
            for(int j=k;j<k+count;j++)x[BASE27+48+j]=(v[j]/sum-1.f/count)*2.1f;
            k+=count;
        }assert(k==80);
    }
};
static Prospect27 glance27;
PUBLIC void load27(const float*weights){memcpy(&glance27,weights,sizeof(Prospect27));}
static int kind27(int h){return h==1?0:h==3?1:h==5?2:3;}
static int ev27(const World&x,const World&z,int j){
    int h=x.hand[j],g=z.hand[j],s=x.pose[j],c=s/4+offset[s%4];
    if(h==g)return -1;
    return h==1?(g==3?0:g==5?1:6):g==9?3:board[c]==8?2:board[c]==7?4:5;
}
struct Seer: Transit{
    int hist[10]={},picked[4]={};
    void note(const World&x,const World&z,int i,int a,int t){
        int j=i^1,from=x.pose[j],to=z.pose[j],event=ev27(x,z,j);
        int code=event>=0?5:from==to?4:from/4!=to/4?to%4:6+to%4;
        for(int r=9;r>0;r--)hist[r]=hist[r-1];
        hist[0]=code+1;
        if(event>=0){for(int r=3;r>0;r--)picked[r]=picked[r-1];picked[0]=event+1;}
        Transit::note(x,z,i,a,t);
    }
    void original(const World&z,int i,int t,float*f,float*h){
        int count=Transit::features(z,i,t,f,h);
        assert(count<=BASE27);fill(f+count,f+NIN,0.f);
        for(int r=0;r<10;r++)if(hist[r])f[BASE27+10*r+hist[r]-1]=1.f;
        for(int r=0;r<4;r++)if(picked[r])f[BASE27+100+7*r+picked[r]-1]=1.f;
    }
    int features(const World&z,int i,int t,float*f,float*h){
        original(z,i,t,f,h);glance27.infer(f);return NIN;
    }
};
EXEC25(NIN,80,48,18,16,Seer)
using forkmemory=Seer;
#include "resume25.h"

namespace horizon27 {
using Mentor=Policy25<BASE27,80,48,18>;
int location(int end,int begin,int r){
    return r+clamp(end-begin,-r,r);
}
int mark(const World&v,const World&z,int j){
    int d=ev27(v,z,j);if(d<0)return -1;
    int s=v.pose[j],c=s/4+offset[s%4];
    if(d==0)return board[c]==2?5:0;
    if(d==1)return board[c]==2?6:1;
    if(d==2)return 2;
    if(d==3)return 3;
    if(d==4)return 4;
    if(d==6)return 7;
    return 8;
}
}
PUBLIC int guide27(int seed,int nrows,int jump,const int*initial,const int*opponents,const float*temps,
        const float*teachers,int nt,float*obs,int16_t*labs,float*report){
    using namespace horizon27;
    int used=0;n=1;rg.seed(seed);
    for(int b=0;b<nrows;b++){
        reset24(initial+2*b);
        int i=b%2,j=1-i,q=opponents[b],begin=0,p=-1,score=0;
        int offset27=rg()%jump;
        Seer m;m.initialize(all[0],i);
        bool greedy=rand25()<.76f;
        const Mentor* net=reinterpret_cast<const Mentor*>(teachers)+rg()%nt;
        World path[401];int a2[400];
        for(int t=0;t<400;t++){
            World z=all[0];path[t]=z;
            int a=p>=0?m.action(z,i,t,p,t-begin):-1;
            float x[NIN+32],h[NA];
            if(t%jump==offset27){
                Seer w=m;
                w.original(z,i,t,obs+size_t(used)*NIN,h);used++;
            }
            if(a<0){
                m.original(z,i,t,x,h);
                p=net->choose(x,h,rand25(),greedy);begin=t;
                a=m.action(z,i,t,p,0);if(a<0)a=4;
            }
            if(rand25()<.011f)a=rg()%5;
            B moves[2],logs[2][NF];
            moves[i]=a;moves[j]=a2[t]=peers[q].sample(z,t,temps[b],j,rand25());
            move24(moves,logs[0]);
            score+=logs[0][5]+logs[1][5];m.note(z,all[0],i,a,t+1);
            if(m.interrupt(z,all[0],i,a,t-begin+1,p))p=-1;
        }
        path[400]=all[0];report[b]=score;
        int index=used-(399-offset27)/jump-1;
        for(int t=offset27;t<400;t+=jump){
            int16_t*v=labs+HEADS27*index++;fill(v,v+HEADS27,-1);
            v[0]=a2[t];v[1]=9;v[9]=7;v[10]=5;v[11]=5;
            int changes=0;
            for(int n=t;n<min(t+38,400);n++){
                int y=mark(path[n],path[n+1],j);if(y<0)continue;
                int delay=n-t;
                if(changes++==0){
                    v[1]=y;v[10]=delay<1?0:delay<3?1:delay<5?2:delay<9?3:delay<15?4:5;
                }
                if(y==2||y==3||y==4){
                    int s=path[n].pose[j],c=s/4+offset[s%4];
                    v[9]=y==4?4:pot[c]+(y==2?0:2);
                    v[11]=delay<3?0:delay<7?1:delay<11?2:delay<16?3:delay<25?4:5;
                    break;
                }
            }
            if(v[9]==7){
                if(changes>=3)v[9]=5;else if(changes>0)v[9]=6;
            }
            int jh=2;
            for(int dt:{4,9,16}){
                if(t+dt<=400)v[jh]=kind27(path[t+dt].hand[j]);
                jh++;
            }
            for(int dt:{3,8}){
                if(t+dt<=400){
                    int r=dt==3?3:4,from=path[t].pose[j]/4,at=path[t+dt].pose[j]/4;
                    v[jh]=location(at%width,from%width,r);
                    v[jh+1]=location(at/width,from/width,r);
                }
                jh+=2;
            }
            for(int h=0;h<HEADS27;h++)assert(v[h]<caps27[h]);
        }
        assert(index==used);
    }
    return used;
}


// Offline simulation of rotated policy votes. No native code is shipped.

namespace altview {
struct Council{
    int n=0;
    Fn team[16];
    void assign(int nv,const int*order,const int*sign,const int*acts,const Fn*input){
        assert(nv<=16);n=nv;
        for(int i=0;i<nv;i++){
            Fn&v=team[i];v=*input;
            for(int p=0;p<NIN;p++)
                for(int k=0;k<80;k++)v.A[order[p]][k]=sign[p]*input->A[p][k];
            for(int k=0;k<18;k++){
                v.c[k]=input->c[acts[k]];
                for(int h=0;h<48;h++)v.C[h][k]=input->C[h][acts[k]];
            }
            order+=NIN;sign+=NIN;acts+=18;
        }
    }
    int choose(const float*x,const float*h,float draw,bool greedy)const{
        float avg[NA]={};
        for(int i=0;i<n;i++){
            auto&p=team[i];
            float a[80],z[48];
            memcpy(a,p.a,sizeof a);memcpy(z,p.b,sizeof z);
            for(int j=0;j<NIN;j++)if(x[j])for(int k=0;k<80;k++)a[k]+=x[j]*p.A[j][k];
            for(int j=0;j<80;j++){float w=tanhf(a[j]);for(int k=0;k<48;k++)z[k]+=w*p.B[j][k];}
            for(int j=0;j<48;j++){float w=tanhf(z[j]);for(int k=0;k<NA;k++)avg[k]+=w*p.C[j][k];}
            for(int j=0;j<NA;j++)avg[j]+=p.c[j];
        }
        float best=-1.e20f;int opt=0;
        for(int j=0;j<NA;j++)if(avg[j]+n*h[j]>best){opt=j;best=avg[j]+n*h[j];}
        return opt;
    }
};
Council committee;
#define Fn Council
#define equivalent equivalentRef27
#define resume25 resumeRef27
#include "resume25.h"
#undef resume25
#undef Fn
}
PUBLIC const void* forms27(int nv,const int*ord,const int*sgn,const int*act,const Fn*net){
    auto w=&altview::committee;
    w->assign(nv,ord,sgn,act,net);return w;
}

