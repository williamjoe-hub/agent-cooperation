// Variable-duration control over complete cooking jobs. Offline only.
#include "prefix24.h"
#include <cassert>
#include <numeric>
using namespace std;
constexpr int NA=9,NX=224,HY=80,HZ=48,NY=16;
struct Job {
    int c=0;        // first interaction
    int goal=0;     // intended vessel
    int task=0;     // carried item or 2 (stage)
    int source=0;
    int end=-1;
    int d=999,dt=999,price=999;
    int a=4,avoid=0,save=0;
    int wait=0;
};
struct TaskSet{
    Job job[NA];
    int best[2]={99,99};
};
int elapsedStage(int u,int d){return u>20?u:max(0,u-d);}
int newStage(int u){return u==21?19:u>20?u-1:23;}
int link24[MAXF][MAXF];
int plans[3][U][24][24];
int level24(int s,int u,int v,int n);
int minDest(int s,int*dest,int n,int avoid=0){
    auto p=paths(s,avoid);
    int c=0,best=100;
    for(int j=0;j<n;j++){
        int d=p[dest[j]].d;
        if(d<best)c=dest[j],best=d;
    }
    return c;
}
inline int minTime(int s,int *dest,int n){
    int x=minDest(s,dest,n);return paths(s)[x].d;
}
// Exact two-delivery single-worker recursion for the no-counter default schedule.
// An unfinished second pot is advanced even when the first pot is being served.
int level24(int s,int u,int v,int n){
    if(n<=0)return 0;
    if(s<0)return 600;
    int&cache=plans[n][s][u][v];if(cache)return cache;
    int answer=600;
    for(int j=0;j<n_pots;j++){
        int p=j?v:u,g=design[j];
        bool onion=p>20;
        int*src=onion?food:dish;
        int count=onion?nfood:ndish;
        for(int k=0;k<count;k++){
            auto a=paths(s)[src[k]];if(a.end<0)continue;
            auto b=paths(a.end)[g];if(b.end<0)continue;
            int d=a.d+b.d,final=b.end;
            if(!onion){
                d=max(d,p+1);
                int x=minDest(final,pass,npass);
                auto e=paths(final)[x];d+=e.d;final=e.end;
            }
            int l=!j?newStage(p):elapsedStage(u,d);
            int r=j?newStage(p):elapsedStage(v,d);
            answer=min(answer,d+level24(final,l,r,n-(!onion)));
        }
    }
    return cache=answer;
}
PUBLIC void config24(){
    chart24();
    memset(plans,0,sizeof plans);
    for(int a=0;a<length;a++){
        for(int c=0;c<length;c++)link24[a][c]=90;
    }
    for(int s=0;s<4*length;s++)if(board[s/4]==1){
        int x=s/4+offset[s%4];
        if(board[x]==1)continue;
        for(int f=0;f<length;f++)if(board[f]!=1)link24[x][f]=min(link24[x][f],int(paths(s)[f].d));
    }
}
int nextPrice(int end,const World&z,int j,int d,int n,int served){
    if(n<=served)return d;
    int u=j==0?newStage(z.stage[0]):elapsedStage(z.stage[0],d);
    int v=j==1?newStage(z.stage[1]):elapsedStage(z.stage[1],d);
    return d+level24(end,u,v,n-served);
}
inline void propose(Job&out,Job cur){
    if(cur.price<out.price||(cur.price==out.price&&cur.dt<out.dt))out=cur;
}
void job24(const World& z,int i,int steps,TaskSet&out,int blocked){
    int h=z.hand[i],s=z.pose[i],q=z.pose[1-i],g=z.hand[1-i];
    int b=blocked?q/4:0;
    int n=steps<=53?1:2;
    auto p=paths(s,b);
    auto consider=[&](int j,int c){
        int pot=design[j],t=z.stage[j],task=t>20?3:5;
        if(h!=1&&h!=task)return;
        int first=c?c:pot;
        Route r=p[first];if(r.end<0)return;
        Route to=c?paths(r.end)[pot]:r;if(to.end<0)return;
        int d=to.d+(c?r.d:0),l=d,f=to.end,w=0;
        if(task==5){
            w=max(0,t+1-d);d+=w;
            auto step=paths(f)[minDest(f,pass,npass)];d+=step.d;f=step.end;
        }
        int v=nextPrice(f,z,j,d,n,task==5);
        Job u{first,pot,task,c,f,r.d,d,v,r.first,b,0,w};
        if(c&&board[c]==2)u.price--;
        propose(out.job[j+2*blocked],u);
    };
    if(h==1){
        for(int j=0;j<n_pots;j++){
            if(z.stage[j]>20)for(int v=0;v<nfood;v++)consider(j,food[v]);
            else for(int v=0;v<ndish;v++)consider(j,dish[v]);
        }
    }else if(h==3||h==5)for(int j=0;j<n_pots;j++)consider(j,0);
    auto soup=[&](int c){
        int entry=c?c:minDest(s,pass,npass,b);
        auto a=p[entry];if(a.end<0)return;
        int end=a.end,d=a.d;
        if(c){
            auto to=paths(end)[minDest(end,pass,npass)];
            d+=to.d;end=to.end;
        }
        int score=nextPrice(end,z,-1,d,n,1);
        propose(out.job[4],Job{entry,0,9,c,end,a.d,d,score,a.first,b,0,0});
    };
    if(h==9)soup(0);
    for(int c=0;c<length;c++){
        if(board[c]!=2)continue;
        if(h==1&&z.stock[c]){
            if(z.stock[c]==9)soup(c);
            for(int j=0;j<n_pots;j++)if(z.stock[c]==(z.stage[j]>20?3:5))consider(j,c);
        }
        if(!blocked&&h!=9&&!z.stock[c]&&p[c].end>=0){
            int v=p[c].end;
            // Stash near an upcoming station. Price the counter's other face independently.
            if(h==3||h==5){
                int dest=h==5?0:1;
                int nxt=closest[v][dest],d=p[c].d;
                Job candidate{c,0,2,0,v,d,d,d+nxt,p[c].first,0,0,0};
                propose(out.job[5],candidate);
            }
            if(h==1||h==3){
                int source=h==1?minDest(s,food,nfood):0;
                int x=source?p[source].end:s;
                if(x<0)continue;
                Route r=paths(x)[c];
                if(r.end<0)continue;
                int dist=source?p[source].d+r.d:r.d;
                int best=-999;
                for(int j=0;j<n_pots;j++){
                    int f=design[j];
                    int gain=closest[r.end][3+j]-link24[c][f];
                    best=max(best,gain);
                }
                if(best<3)continue;
                int entry=source?source:c;
                Job candidate{entry,c,2,source,r.end,p[entry].d,dist,dist+closest[r.end][0]-best,p[entry].first,0,best,0};
                propose(out.job[6],candidate);
            }
        }
    }
    if(blocked){
        for(int j=0;j<2;j++){
            if(out.job[j+2].c==out.job[j].c&&out.job[j+2].a==out.job[j].a)out.job[j+2]=Job{};
        }
    }
}
static int adjacent24(int s,int c){
    for(int a=0;a<4;a++)if(adj[s][a]/4==c)return a;
    return -1;
}
int escape24(const World&z,int i,const Memo&m,int t,int prefer){
    int s=z.pose[i],q=z.pose[1-i],d=q/4;
    int l=adjacent24(s,d);
    if(l>=0&&m.blocked==1&&q%4!=l)return 4;
    int a=4,best=-999;
    for(int j=0;j<4;j++){
        int v=adj[s][j];if(v/4==s/4||v/4==d)continue;
        int f=0;
        for(int k=0;k<4;k++)f+=adj[v][k]/4!=v/4;
        int score=3*f+(prefer?int(j==s%4)*7:0)+((t/5+j)%4);
        if(score>best)a=j,best=score;
    }
    return a;
}
struct Record:Memo{
    int next=-1,seq=0,age=0,last=4,press=0,inactive=0,yields=0;
    int fed[2]={},served[2]={};
    int aux=0,tries=0,totalSteps=0;
    int contact[4]={},low=0,prev=4;
    void note(const World&z,const World&y,int i,int a){
        watch(z,y,i,a);
        int s=z.pose[i],q=z.pose[i^1],c=q/4+offset[q%4];
        if(board[c]==8&&z.hand[1-i]!=y.hand[1-i]){
            if(z.hand[1-i]==3)fed[pot[c]]++;
            if(z.hand[1-i]==5)served[pot[c]]++;
        }
        age=(y.hand[i]==z.hand[i]&&s==y.pose[i])?age+1:0;
        int adjacent=adjacent24(s,q/4);
        if(adjacent>=0)contact[adjacent]++;
        press=blocked?8:max(0,press-1);
        inactive=since>15?inactive+1:0;
        last=a;totalSteps++;
    }
};


int features24(const World&z,int i,int t,const Record&m,TaskSet&out,float*F,float*prior){
    int s=z.pose[i],q=z.pose[1-i],h=z.hand[i],g=z.hand[1-i],pos=0;
    auto put=[&](float x){if(pos<NX)F[pos]=x;pos++;};
    int need=0,left=24,busy=0;
    for(int j=0;j<n_pots;j++){
        int u=z.stage[j];need+=max(0,u-20);left=min(u,left);busy+=u<=20;
    }
    int stock[10]={};
    for(int x=0;x<length;x++)stock[z.stock[x]]++;
    job24(z,i,400-t,out,0);job24(z,i,400-t,out,1);
    int score[5],best=999;float cost[5]={};
    for(int v=0;v<5;v++){
        Job& u=out.job[v];
        if(!u.c){score[v]=999;continue;}
        int p=u.price;
        if(t>337 && u.task==5 && u.dt<=400-t)p-=4;
        if(u.task==9)p-=14;
        int enter=adj[s][u.a]/4;
        if(enter==q/4)p+=m.blocked?14:3+min(7,m.still[1]);
        if(v>=2&&v<4)p+=1;
        if(u.task==5&&g==5&&busy==1&&m.hold[1]<19)p+=9;
        if(u.task==3&&g==3&&need==1&&m.hold[1]<15)p+=8;
        if(u.task==5&&g!=5&&u.wait&&need&&m.total[1][2]>0)p-=min(5,u.wait);
        score[v]=p;
        best=min(best,p);
    }
    bool active=best!=999;
    int close=adjacent24(s,q/4);
    put(i);put(n_pots==2);put((400-t)*.0025f);put(t>344);put(t>370);put(t<30);
    put(need/6.f);put(busy*.5f);put(left/23.f);put(left==0);
    put(need==1);put(need==0);put(busy==1);
    for(int h0:{h,g})for(int j:{1,3,5,9})put(h0==j);
    for(int v:{3,5,9})put(min(2,stock[v])*.5f);
    int degrees=0;
    for(int cell:{s,q}){
        int d=0;
        for(int a=0;a<4;a++){put(cell%4==a);d+=adj[cell][a]/4!=cell/4;}
        degrees+=d;put(d*.25f);
        for(int j=0;j<3;j++)put(min(18,closest[cell][j])*.065f);
        for(int j=0;j<3;j++)put(closest[cell][j]<=2);
    }
    put(close>=0);put(close==s%4);put(adj[q][q%4]/4==s/4);
    put(min(m.blocked,3)/3.f);put(m.jam/6.f);put(min(m.since,36)/36.f);
    put(min(m.age,8)*.125f);put(min(m.inactive,30)/30.f);
    put(m.press*.125f);put(min(40,t)*.025f);
    float scale=1.f/max(35,t);
    for(int a=0;a<2;a++){
        put(min(1.f,m.hold[a]*.045f));put(min(1.f,m.still[a]*.1f));
        for(int v=0;v<7;v++)put(min(1.7f,m.total[a][v]*scale*(v==6?1:v==0||v==2?15.f:28.f)));
    }
    for(int j=0;j<2;j++){
        int p=j<n_pots?z.stage[j]:24;
        int c=design[j<n_pots?j:0];
        for(int v:{0,21,22,23})put(v==p);
        put(p<=20);put(min(20,p)*.05f);
        auto u=paths(s)[c];auto r=paths(q)[c];
        for(int x:{u.d,r.d})put(min(x,18)*.07f);
        put(u.d<=r.d);put(r.d<=2);put(u.d<=2);
        put(min(2.f,scale*30*m.fed[j]));put(min(2.f,scale*40*m.served[j]));
        int l=j<n_pots?u.end:-1;
        for(int a=0;a<3;a++)put(l<0?0:min(20,closest[l][a])*.06f);
        put(p<=20&&r.d+3>=p);
        put(p<=20&&u.d+3>=p);
    }
    put(active);put(best>=400-t);put(min(145,best)*.008f);
    fill(prior,prior+NA,-1e5f);
    for(int v=0;v<7;v++){
        Job&u=out.job[v];
        if(!u.c){for(int x=0;x<14;x++)put(0);continue;}
        bool hit=adj[s][u.a]/4==q/4;
        if(v<5)prior[v]=-.28f*min(23,score[v]-best);
        if(v==5)prior[v]=active?-4.25f:0.f;
        if(v==6 && need>0 && stock[3]<3)prior[v]=-4.55f+.21f*min(10,u.save);
        if(v==6&&(!need||stock[3]>=3))prior[v]=-1e5f;
        put(1);put(u.task==3);put(u.task==5);put(u.task==9);
        put(u.d*.05f);put(u.dt*.035f);put(min(22,u.wait)*.05f);
        put(hit);put(adj[s][u.a]/4==adj[q][q%4]/4);put(u.a==5);
        put(board[u.c]==2);put(min(15,paths(q)[u.c].d+0)*.075f);
        put(v==6?u.save*.1f:v==5?0.f:clamp((score[v]-best)*.09f,0.f,1.8f));
        put(v<5&&score[v]==best);
    }
    if(close>=0||m.press||!active||m.since>=18){
        prior[7]=!active&&!out.job[5].c?0.f:m.blocked>=2?-.8f:-3.2f;
        if(active&&(h==9||h==5)&&close<0)prior[7]=-5.2f;
    }
    if(m.press||m.blocked||(!active&&!out.job[5].c)||m.since>=23)
        prior[8]=m.blocked==1?-1.15f:-3.8f;
    return pos;
}
struct Policy {
    float A[NX][HY],a[HY],B[HY][HZ],b[HZ],C[HZ][NA+1],c[NA+1];
    int choose(float *x,float*h,float draw,bool greedy)const{
        float m[HY],u[HZ],v[NA+1];
        memcpy(m,a,sizeof a);memcpy(u,b,sizeof b);memcpy(v,c,sizeof c);
        for(int j=0;j<NX;j++)if(x[j])for(int k=0;k<HY;k++)m[k]+=x[j]*A[j][k];
        for(int j=0;j<HY;j++){float s=tanhf(m[j]);for(int k=0;k<HZ;k++)u[k]+=s*B[j][k];}
        for(int j=0;j<HZ;j++){float s=tanhf(u[j]);for(int k=0;k<NA;k++)v[k]+=s*C[j][k];}
        for(int k=0;k<NA;k++)v[k]+=h[k];
        int choice=max_element(v,v+NA)-v;
        if(greedy)return choice;
        float total=0,top=v[choice];
        for(int k=0;k<NA;k++){total+=expf(v[k]-top);v[k]=total;}
        for(int k=0;k<NA;k++)if(draw*total<v[k])return k;
        return choice;
    }
};
static int control24(const World&z,int i,int t,const Record&m,const Job&job,int option,int span){
    if(option==7)return escape24(z,i,m,t,t%3==0);
    if(option==8)return 4;
    int s=z.pose[i],q=z.pose[1-i],b=job.avoid;
    if(!job.c)return -1;
    if(job.source&&board[job.c]==2&&!z.stock[job.c])return -1;
    if(!job.source&&job.task==2&&z.stock[job.c])return -1;
    if(job.goal&&board[job.goal]==8){
        int p=z.stage[pot[job.goal]];
        if((p>20)!=(job.task==3))return -1;
    }
    if(b==s/4)b=0;
    auto r=paths(s,b)[job.c];
    if(r.end<0)return -1;
    if(r.first==5&&board[job.c]==8&&job.task==5&&z.stage[pot[job.c]]>0)return 4;
    return r.first;
}


static mt19937 gen24;
float random24(){return float(gen24()>>8)/float(1u<<24);}
PUBLIC int play25(int seed,int batches,int greedy,const int* init,const int* partner,const float* temps,
        const Policy* fn,float*obs,float*hints,float*roll,int*counts){
    int used=0;gen24.seed(seed);n=1;
    for(int j=0;j<batches;j++){
        reset24(init+2*j);
        int t=0,i=j%2,q=partner[j],start=used;
        Record m;
        while(t<400){
            float *f=obs+NX*used,*h=hints+NA*used,*y=roll+NY*used;
            TaskSet choices;
            int d=features24(all[0],i,t,m,choices,f,h);
            if(d>NX)return -d;
            fill(f+d,f+NX,0.f);
            int opt=fn->choose(f,h,random24(),greedy);
            Job job=choices.job[opt];
            int begin=t;
            fill(y,y+NY,0.f);
            y[0]=opt;y[1]=t;y[2]=j;y[3]=q;
            while(t<400){
                World z=all[0];
                int a=control24(z,i,t,m,job,opt,t-begin);
                if(a<0){
                    if(t>begin)break;
                    a=escape24(z,i,m,t,true);
                }
                B acts[2],raw[2][NF];
                acts[i]=a;
                int b=4;
                if(q>=0)b=peers[q].sample(z,t,temps[j],1-i,random24());
                else if(q==-2)b=gen24()%5;
                else if(q==-3&&random24()<.16f)b=gen24()%5;
                acts[i^1]=b;
                move24(acts,raw[0]);
                m.note(z,all[0],i,a);t++;
                for(int side=0;side<2;side++){
                    auto v=raw[i^side];int id=5+4*side;
                    y[id]+=v[2];y[id+1]+=v[3];y[id+2]+=v[4];y[id+3]+=v[5];
                }
                y[13]+=raw[i][7];y[14]+=raw[i][8];y[15]+=raw[i][6];
                if(z.hand[i]!=all[0].hand[i]||m.blocked>=1||opt>=7||t-begin>=17)break;
                if(job.avoid && z.pose[1-i]/4!=all[0].pose[1-i]/4 && t-begin>=2)break;
                if(m.age>=6&&a!=4)break;
            }
            y[4]=t-begin;used++;
        }
        counts[j]=used-start;
    }
    return used;
}
static Record online;
static int selected=-1,tick=0;
static Job work;
PUBLIC int step25(const int*buf,int i,int t,int last,const Policy*fn,float*x,float*h){
    World z={};
    z.pose[0]=buf[0];z.pose[1]=buf[1];z.hand[0]=buf[2];z.hand[1]=buf[3];z.stage[0]=buf[4];z.stage[1]=buf[5];
    for(int c=0;c<length;c++)z.stock[c]=B(buf[6+c]);
    if(last<0){online=Record{};selected=-1;}
    else{
        auto&a=all[0];
        online.note(a,z,i,last);
        if(a.hand[i]!=z.hand[i]||online.blocked||selected>=7||t-tick>=17||(work.avoid&&a.pose[1-i]/4!=z.pose[1-i]/4&&t-tick>=2)||(online.age>=6&&last!=4))selected=-1;
    }
    all[0]=z;
    int act=selected<0?-1:control24(z,i,t,online,work,selected,t-tick);
    if(act>=0)return act;
    TaskSet choices;
    int d=features24(z,i,t,online,choices,x,h);if(d>NX)return -d;
    fill(x+d,x+NX,0.f);
    selected=fn->choose(x,h,0.f,true);work=choices.job[selected];tick=t;
    act=control24(z,i,t,online,work,selected,0);
    if(act<0)act=escape24(z,i,online,t,true);
    return 10*(1+selected)+act;
}

