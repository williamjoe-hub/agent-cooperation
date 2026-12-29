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
constexpr int NIN=480,NA=18;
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
EXEC25(NIN,80,48,NA,16,Roam)


