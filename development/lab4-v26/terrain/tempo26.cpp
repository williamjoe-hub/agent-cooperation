// Geometry-relative, event-based option learning. Offline only, one process per worker.
#include "../../lab4-v25/build/act/partner.h"
constexpr int NX=144, ACA=6;
int linked[5][5], sites[5], deg[MAXF], singlefile;
PUBLIC void setup26(){
    chart24();
    sites[0]=food[0];sites[1]=dish[0];sites[2]=pass[0];sites[3]=design[0];sites[4]=design[1];
    singlefile=1;
    for(int c=0;c<length;c++)if(board[c]==1){
        int x=0;for(int d:offset)x+=board[c+d]==1;
        deg[c]=x;
        if(x!=2)singlefile=0;
    }
    for(int a=0;a<5;a++)for(int b=0;b<5;b++){
        int d=90;
        for(int s=0;s<length*4;s++)if(board[s/4]==1&&s/4+offset[s%4]==sites[a])d=min(d,(int)paths(s)[sites[b]].d);
        linked[a][b]=d;
    }
}
struct Tempo{
    Memo memo{};
    int chosen=-1,last=-1,slot=-1,expected=-1,oldv=0,oldhot=0,jam=0,prev=-1,loop=0;
    int pots[2][2]={};
    int target[ACA];
    int rwalk=0,nearmiss=0;
    void initialize(const World&,int){}
    void note(const World&z,const World&n,int i,int a,int t){
        memo.watch(z,n,i,a);
        for(int side=0;side<2;side++){
            int j=i^side,s=z.pose[j],c=s/4+offset[s%4];
            if(z.hand[j]==3&&n.hand[j]==1&&board[c]==8)pots[side][pot[c]]++;
        }
        int s=z.pose[i],p=n.pose[i];
        if(prev==p/4&&s/4!=p/4)loop=min(7,loop+2);else loop=max(0,loop-1);
        prev=s/4;
        if(z.hand[i]!=n.hand[i])loop=0;
        last=a;
    }
    int partner(const World&z,int i,int t,int style){
        int s=z.pose[i],q=z.pose[i^1],h=z.hand[i],v=z.hand[i^1];
        int a=z.stage[0],b=z.stage[1];
        int low=min(a,b),high=max(a,b);
        auto p=paths(s);
        int mode=style-1;
        int temper=mode%4;
        int goal=-1;
        bool selfish=mode&32;
        int lead=(int[]){20,9,3,-1}[(mode/4)%4];
        float noise=(mode&16)?.122f:.035f;
        if(mode&64)noise=.213f;
        if(rand25()<noise)return (int)(rg()%6);
        if((mode&128)&&rand25()<.15f)return 4;
        if(h==9)goal=pass[0];
        else if(h==3&&high>20){
            int f=(int[]){0,2,6,9}[temper];
            if(a<=20)goal=design[1];
            else if(b<=20)goal=design[0];
            else{
                int x=p[design[0]].d-p[design[1]].d+f*(a-b);
                if(temper==3)x+=linked[0][3]-linked[0][4];
                int m=(mode&64)?(int)(rg()%4)-2:0;
                goal=design[x+m>0];
            }
        }else if(h==5&&low<=20){
            int x=p[design[0]].d+max(0,a-p[design[0]].d)/(temper%2?1:4);
            int y=p[design[1]].d+max(0,b-p[design[1]].d)/(temper%2?1:4);
            goal=design[(a>20)||(b<=20&&x>y)];
            if(p[goal].d==1&&z.stage[pot[goal]])return rand25()<.035f?(int)(rg()%5):4;
        }else if(h==1){
            int onion=food[0],plate=dish[0];
            if(!(mode&128)){
                for(int c=0;c<length;c++)if(z.stock[c]){
                    if(z.stock[c]==3&&p[c].d<p[onion].d)onion=c;
                    if(z.stock[c]==5&&p[c].d<p[plate].d)plate=c;
                    if(z.stock[c]==9)goal=c;
                }
            }
            if(goal<0){
                bool try_plate=low<=20&&(v!=5||high<=20||selfish);
                bool ready=low<=lead||(lead<0&&low<=p[plate].d+linked[1][a<b?3:4]+1);
                if(try_plate&&(ready||high<=20))goal=plate;
                else if(high>20||v==5)goal=onion;
                else goal=plate;
            }
        }
        if(goal<0){
            int cost=99;
            for(int c=0;c<length;c++)if(board[c]==2&&!z.stock[c]&&p[c].d<cost)goal=c,cost=p[c].d;
            if(goal<0)return 4;
        }
        int act=p[goal].first;
        if(adj[s][act]/4==q/4){
            if(mode%3==1)return rand25()<.19f?int(rg()%5):4;
            auto route=paths(s,q/4)[goal];
            if(route.d<=p[goal].d+4||(mode%3==2&&route.d<90))return route.first;
            if(rand25()<(v==9?.8f:.32f)){
                int choice[4],cnt=0;
                for(int u=0;u<4;u++)if(adj[s][u]/4!=q/4&&adj[s][u]/4!=s/4)choice[cnt++]=u;
                if(cnt)return choice[rg()%cnt];
            }
            return 4;
        }
        return act;
    }
    int features(const World&z,int i,int t,float*x,float*hints){
        int j=i^1,s=z.pose[i],q=z.pose[j],h=z.hand[i],v=z.hand[j];
        int a=z.stage[0],b=z.stage[1],lo=min(a,b),hi=max(a,b);
        int open=max(0,a-20)+max(0,b-20),hot=(a<=20)+(b<=20);
        auto p=paths(s),r=paths(q);
        int available=0,cnt=0;
        auto add=[&](float a){x[cnt++]=a;};
        add(t/400.f);add((400-t)<44);add((400-t)<23);add((400-t)<12);add(min(1.f,(400-t)/48.f));
        add(open/6.f);add(open==1);add(open==0);add(hot*.5f);add(lo<=4);add(lo<=11);add(hi<=20);
        add(singlefile);add(hi==21);add(hi==22);add(memo.jam/6.f);add(loop/7.f);
        add(min(1.f,memo.since/24.f));
        for(int b=0;b<2;b++){
            int who=i^b,pos=z.pose[who],hand=z.hand[who],block=z.pose[who^1]/4;
            for(int g:{1,3,5,9})add(hand==g);
            add(deg[pos/4]/4.f);add(min(1.f,memo.hold[b]/20.f));add(min(1.f,memo.still[b]/11.f));
            add(memo.hold[b]>=23);add(memo.still[b]>=6);
            for(int k=0;k<7;k++)add(min(1.45f,memo.total[b][k]*(k==6?1.4f:18.f)/(t+26.f)));
            auto path=paths(pos),other=paths(pos,block);
            for(int c:sites){
                int d=path[c].d;
                add(min(d,20)*.07f);
                add(min(7,other[c].d-d)/7.f);
                add(adj[pos][path[c].first]/4==block);
            }
        }
        for(int m=0;m<2;m++){
            int c=design[m],t0=z.stage[m],index=3+m,d0=p[c].d,d1=r[c].d;
            for(int n:{0,21,22,23})add(t0==n);
            add(t0<=20);add(min(20,t0)*.05f);add(t0<=3);add(t0<=10);
            add(d0<d1);add(d1<=2);add(d0<=2);
            for(int a=0;a<3;a++){add(linked[a][index]*.075f);add(linked[index][a]*.075f);}
            for(int b=0;b<2;b++){
                add(min(1.45f,pots[b][m]*22.f/(t+25.f)));
                int dist=closest[z.pose[i^b]][1]+linked[1][index];
                add(t0<=20&&dist>=t0);
                add(min(1.f,max(0,t0-dist)/12.f));
            }
            add(min(1.f,max(0,linked[0][index]+linked[index][0]-8)/12.f));
        }
        add(linked[0][1]*.075f);add(linked[1][0]*.075f);add(linked[2][0]*.075f);
        add(linked[2][1]*.075f);add(linked[3][4]*.075f);
        for(int c=0;c<5;c++)add((p[sites[c]].d-r[sites[c]].d)*.08f);
        int dump=-1,rack=-1,discard=999,priority=999;
        for(int c=0;c<length;c++)if(board[c]==2&&p[c].d<90){
            int g=z.stock[c];
            if(!g){
                int cost=2*p[c].d+closest[p[c].end][h==3?1:0];
                if(cost<discard)dump=c,discard=cost;
            }else{
                int score=(int)p[c].d-(g==9?60:g==5&&hot&&v!=5?8:0);
                if((g==9||g==3&&open||g==5&&hot)&&score<priority)rack=c,priority=score;
            }
        }
        add(rack<0?0:p[rack].d*.08f);add(rack>=0&&z.stock[rack]==3);add(rack>=0&&z.stock[rack]==5);
        fill(hints,hints+ACA,-90.f);fill(target,target+ACA,-1);
        auto set=[&](int opt,int c,float l){target[opt]=c;hints[opt]=l;available++;};
        if(h==1){
            if(open||v==5)set(0,food[0],.7f-.12f*p[food[0]].d-(v==3&&open==1?1.7f:0)-(open==0?1.5f:0));
            if(hot||lo==21&&v==3)set(1,dish[0],(hot?lo<=12?1.65f:.36f:-1.35f)-.12f*p[dish[0]].d-(v==5&&hot==1?2.85f:0));
            if(rack>=0)set(2,rack,(z.stock[rack]==9?6.f:z.stock[rack]==5?1.03f:.75f)-.13f*p[rack].d);
        }else if(h==3||h==5){
            for(int m=0;m<2;m++){
                int c=design[m],t0=z.stage[m];
                if(h==3&&t0>20){
                    float cost=p[c].d+.48f*linked[3+m][0]+2.4f*(t0-21);
                    set(m,c,1.8f-.22f*cost-(t0==21&&v==3&&r[c].d<p[c].d?1.1f:0));
                }else if(h==5&&t0<=20){
                    float cost=max(int(p[c].d),t0+1)+.62f*linked[3+m][2];
                    set(m,c,1.94f-.22f*cost-(v==5&&r[c].d<p[c].d?1.1f:0));
                }
            }
            if(!available&&dump>=0)set(3,dump,0);
        }else if(h==9)set(4,pass[0],0);
        if(!available||memo.jam>=3||loop>=4)set(5,-1,available?-1.25f:0);
        return cnt;
    }
    int action(const World&z,int i,int t,int opt,int dt){
        int s=z.pose[i],q=z.pose[i^1],h=z.hand[i],v=z.hand[i^1];
        if(!dt){chosen=target[opt];oldhot=(z.stage[0]<=20)+(z.stage[1]<=20);oldv=v;}
        int c=chosen;
        if(c<0){
            int best=-999,move=4;
            for(int a=0;a<4;a++){
                int x=adj[s][a]/4;
                if(x==s/4||x==q/4)continue;
                int score=deg[x]*2+(x!=prev)*4-(x==adj[q][q%4]/4)*3;
                if(score>best)best=score,move=a;
            }
            return move;
        }
        auto path=paths(s)[c];int a=path.first;
        if(a==5){
            if(h==5&&board[c]==8&&z.stage[pot[c]]>0)return 4;
            return 5;
        }
        bool hit=adj[s][a]/4==q/4;
        bool conflict=adj[s][a]/4==adj[q][q%4]/4;
        if(hit||memo.jam||conflict&&memo.still[1]==0){
            auto other=paths(s,q/4)[c];
            if(other.d<90&&(other.d<=path.d+3+memo.jam||hit&&memo.still[1]>=6))return other.first;
            if(hit&&memo.jam>=2&&other.d<90)return other.first;
            if(hit&&memo.jam>=2&&other.d==90&&memo.still[1]<9){
                int best=999,move=4;
                for(int u=0;u<4;u++){
                    int pos=adj[s][u],x=pos/4;
                    if(x==q/4||x==s/4)continue;
                    int score=paths(pos)[c].d-3*deg[x];
                    if(score<best)best=score,move=u;
                }
                return move;
            }
            if(!hit&&conflict&&memo.jam)return 4;
        }
        return a;
    }
    bool interrupt(const World&z,const World&u,int i,int a,int dt,int opt){
        if(z.hand[i]!=u.hand[i]||opt==5||dt>=17||memo.blocked>=2||loop>=4)return true;
        if(chosen<0)return true;
        if(board[chosen]==2&&z.stock[chosen]!=u.stock[chosen])return true;
        int h=u.hand[i],v=u.hand[i^1],hot=(u.stage[0]<=20)+(u.stage[1]<=20);
        if(board[chosen]==8&&((h==3)!=(u.stage[pot[chosen]]>20)))return true;
        if(h==1&&(oldhot!=hot||v!=oldv&&(v==5||oldv==5)))return true;
        return a==5;
    }
};
EXEC25(NX,48,32,ACA,16,Tempo)

