// Role adaptation for shared rooms and rings. Train high level actions with real partner histories.
#include "story26.h"
constexpr int NIN=448,NA=18;
int tops[4],ntop;
static int edgecount(int cell){
    int count=0;for(int a:offset)if(cell+a>=0&&cell+a<length&&board[cell+a]==1)count++;return count;
}
PUBLIC void setup25(){
    chart24();ntop=0;
    for(int c=0;c<length;c++)if(board[c]==2&&c%width==3&&edgecount(c)>=2&&ntop<4)tops[ntop++]=c;
}
int near25(int s,int*arr,int n){
    auto path=paths(s);int v=-1,price=90;
    for(int q=0;q<n;q++){int c=arr[q],d=path[c].d;if(d<price)v=c,price=d;}
    return v;
}
struct Action{
    int c=-1,item=0,priority=0;
};
static int step25(int s,int q,int target,int pressure,int jam,int obst){
    Route r=paths(s)[target];
    if(r.d==90)return -1;
    if(r.first==5)return 5;
    int f=adj[s][r.first]/4;
    int other=q/4;
    bool hop=f==other;
    bool cross=f==adj[q][q%4]/4;
    if(!hop&&!cross&&jam==0)return r.first;
    Route b=paths(s,other)[target];
    if(b.d<90 && b.first!=r.first && (b.d<=r.d+(hop?2:0)+2*pressure+2*jam||hop&&obst>=3))return b.first;
    if(hop&&jam&&b.d==90&&obst<=3)return r.first;
    if(hop&&jam&&b.d==90){
        int best=90,a=-1;
        for(int u=0;u<4;u++){
            int p=adj[s][u],y=p/4;
            if(y==other||y==s/4)continue;
            int score=paths(p)[target].d-2*edgecount(y);
            if(score<best)best=score,a=u;
        }
        if(a>=0)return a;
    }
    if(hop&&pressure>=1&&obst<4&&b.d>r.d+2)return 4;
    if(!hop&&cross&&jam>0&&b.first==r.first)return 4;
    return r.first;
}
struct Canto{
    Memo memo{};
    int last=-1,contacts[2]={},got[2][2]={},sent[2][2]={},onpot[2][2][2]={};
    float trend[2][7]={};
    int before[2]={-1,-1};
    int tail=0,empty=0,failure=0;
    int target[12],intent[12];
    void initialize(const World&z,int i){}
    void note(const World&x,const World&z,int i,int a,int t){
        memo.watch(x,z,i,a);last=a;
        tail=x.pose[i]==z.pose[i]&&x.hand[i]==z.hand[i]?tail+1:0;
        int idle=1;
        for(int b=0;b<2;b++){
            int j=i^b,s=x.pose[j],r=z.pose[j],h=x.hand[j],g=z.hand[j],c=s/4+offset[s%4];
            bool moved=s/4!=r/4;
            int cur=-1;
            if(moved){
                if(before[b]==r/4)contacts[b]++;
                before[b]=s/4;
                cur=6;
            }
            if(h!=g){
                bool pot=board[c]==8,goal=board[c]==7;
                cur=g==3?0:g==5?1:h==3&&pot?2:g==9&&pot?3:h==9&&goal?4:5;
                if(pot||goal)idle=0;
                if(pot)onpot[b][::pot[c]][h==5]++;
                if(board[c]==2){
                    if(h==1)got[b][g==5]++;else sent[b][h==5]++;
                }
            }
            for(int k=0;k<7;k++)trend[b][k]=trend[b][k]*.963f+float(k==cur);
        }
        empty=idle?empty+1:0;
        int j=1-i;
        failure=x.pose[j]==z.pose[j]&&x.hand[j]==z.hand[j]?failure+1:0;
    }
    void menu(const World&z,int i){
        int s=z.pose[i],h=z.hand[i],g=z.hand[1-i];
        auto p=paths(s);
        int need=0,l=23;
        for(int j=0;j<n_pots;j++){need+=max(0,z.stage[j]-20);l=min(l,z.stage[j]);}
        fill(target,target+12,-1);fill(intent,intent+12,0);
        for(int j=0;j<min(nfood,2);j++)if(p[food[j]].d<90)target[j]=food[j],intent[j]=3;
        target[1]=14;intent[1]=z.stock[14];
        target[2]=near25(s,dish,ndish);intent[2]=5;
        for(int j=0;j<n_pots;j++)target[3+j]=design[j],intent[3+j]=z.stage[j]>20?3:5;
        target[5]=near25(s,pass,npass);intent[5]=9;
        for(int j=0;j<ntop;j++)if(p[tops[j]].d<90)target[6+j]=tops[j],intent[6+j]=z.stock[tops[j]];
        int d=90,v=90;
        for(int c=0;c<length;c++)if(board[c]==2&&p[c].d<90){
            int r=z.stock[c];
            if(!r){
                int cost=3*p[c].d+min(15,closest[p[c].end][h==3?1:0]);
                if(cost<d)d=cost,target[10]=c;
            }else{
                int cost=p[c].d+(r==9?-20:r==3?!need*8:l<=20?(l<=8?-5:1):8);
                if(cost<v)v=cost,target[11]=c,intent[11]=r;
            }
        }
    }
    int features(const World&z,int i,int t,float*f,float*h){
        menu(z,i);
        int used=0;
        auto add=[&](float x){f[used++]=x;};
        int j=1-i,hand=z.hand[i],mate=z.hand[j],q=z.pose[j],s=z.pose[i];
        int l=23,need=0,busy=0,load=0,plates=0;
        for(int k=0;k<n_pots;k++){l=min(l,z.stage[k]);need+=max(0,z.stage[k]-20);busy+=z.stage[k]<=20;}
        for(int c=0;c<length;c++)if(z.stock[c]){load+=z.stock[c]==3;plates+=z.stock[c]==5;}
        add(t/400.f);add(t>340);add(t>367);add(t>385);add(min(1.f,(400-t)*.022f));add(need/6.f);add(busy*.5f);
        add(need==0);add(need==1);add(load/3.f);add(plates*.5f);add(l<=20);add(l<=10);add(l<=3);
        auto p=paths(s);auto r=paths(q);
        for(int b=0;b<2;b++){
            int u=z.pose[i^b],v=u/4;
            for(int c=1;c<=7;c++)add(v%width==c);
            for(int y=1;y<=7;y++)add(v/width==y);
            for(int a=0;a<4;a++)add(u%4==a);
            for(int a:{1,3,5,9})add(z.hand[i^b]==a);
            for(int a=0;a<5;a++)add(min(16,closest[u][a])*.07f);
            add(edgecount(v)/4.f);
            add(min(1.f,memo.hold[b]/23.f));add(memo.hold[b]>=10);add(memo.hold[b]>=22);
            add(min(1.f,memo.still[b]/13.f));add(memo.still[b]>=3);add(memo.still[b]>=8);
            for(int a=0;a<7;a++){
                add(min(1.6f,memo.total[b][a]*(a==6?1.4f:14.f)/(t+16.f)));
                add(min(1.8f,trend[b][a]*(a==6?.057f:.6f)));
                add(memo.total[b][a]!=0);
            }
            for(int a=0;a<2;a++){
                add(got[b][a]>0);add(sent[b][a]>0);
                add(min(1.f,got[b][a]*27.f/(t+11.f)));add(min(1.f,sent[b][a]*27.f/(t+11.f)));
            }
            add(min(1.f,contacts[b]*8.f/(t+10.f)));
        }
        for(int v=0;v<2;v++){
            if(v>=n_pots){for(int n=0;n<18;n++)add(0);continue;}
            int a=z.stage[v],c=design[v];
            for(int u:{0,21,22,23})add(a==u);
            add(a<=20);add(min(20,a)/20.f);add(a<=6);add(a<=13);add(a<=2);add(max(a-20,0)/3.f);
            add(a<=20&&p[c].d+2>=a);add(a<=20&&r[c].d+2>=a);
            add(p[c].d<=r[c].d);add(r[c].d<=2);
            for(int role=0;role<2;role++)for(int g=0;g<2;g++)add(min(1.4f,onpot[role][v][g]*32.f/(t+18.f)));
        }
        add(memo.jam/6.f);add(min(1.f,memo.blocked*.33f));add(memo.blocked>=1);
        add(min(1.f,tail/9.f));add(min(1.f,failure/14.f));add(min(1.f,empty/30.f));add(empty>24);add(empty>46);
        add((s/4%width-q/4%width)/7.f);add((s/4/width-q/4/width)/7.f);
        for(int a=0;a<6;a++)add(last==a);
        for(int n=0;n<NA;n++)h[n]=-80.f;
        int good=0,near=0;
        for(int u=0;u<4;u++)near|=adj[s][u]/4==q/4;
        for(int a=0;a<12;a++){
            int c=target[a],u=intent[a];
            if(c<0||p[c].d>=90){
                for(int k=0;k<10;k++)add(0);
                continue;
            }
            int d=p[c].d;
            int act=p[c].first;
            bool hit=adj[s][act]/4==q/4;
            float x=-80.f;
            int col=s/4%9,y=s/4/9,qc=q/4%9;
            bool left=col<=2;
            int want=max(z.stage[1]-20,0);
            if(a==0&&hand==1)x=3.55f-.21f*d-1.45f*(!need)-1.2f*(need==1&&mate==3);
            if(a==1&&!u&&hand==3&&col==4)x=1.1f-.2f*d+.95f*(mate==1&&qc>=6);
            if(a==2&&hand==1)x=(l<=20?(l<=12?4.35f:3.1f):-1.15f)-.23f*d-(mate==5?1.6f:0.f);
            if((a==3||a==4)&&hand==u){
                int v=z.stage[a-3];
                x=u==3?5.f-(v-21)*.55f-.21f*d:6.2f-max(v,d)*.25f;
                if(a==4&&u==3)x+=.84f;
            }
            if(a==5&&hand==9)x=7.f;
            if(a>=6&&a<=9){
                if(hand==3&&left&&!u&&load<3)x=3.35f-.29f*d+.72f*(want>load+1)+.4f*(a==6||a==8)-.6f*load;
                if(hand==1&&u==3&&!left&&need)x=4.45f-.27f*d+.87f*(want>0);
                if(hand==1&&u==5&&busy)x=3.8f-.31f*d;
                if(hand==1&&u==9)x=6.8f-.28f*d;
            }
            if(a==10&&(hand==3||hand==5))x=(hand==3?(need?-3.5f:-.2f):(busy?-3.3f:2.f))-.4f*d;
            if(a==11&&hand==1&&u&&(!left||u!=3||c%9!=3))x=(u==9?7.5f:u==5?(busy&&mate!=5?4.3f:-2.f):need?3.6f:-2.2f)-.31f*d;
            if(x>-20.f&&hit)x-=.8f;
            h[a]=x;
            good+=x>-1.f;
            add(1);add(u==3);add(u==5);add(u==9);add(min(16,d)*.067f);add(min(16,(int)r[c].d)*.067f);
            add(hit);add(act==5);add(adj[s][act]/4==adj[q][q%4]/4);add(x>-20.f);
        }
        bool fight=near||memo.blocked||memo.jam||empty>27;
        h[12]=fight?(memo.blocked?-1.f:-3.3f):-80.f;
        h[13]=good?-3.f:-.86f;
        for(int a=0;a<4;a++){
            int v=adj[s][a],c=v/4;
            add(c==q/4);add(c==s/4);add(c==adj[q][q%4]/4);add(edgecount(c)/4.f);
            if(c!=s/4&&c!=q/4)h[14+a]=fight?(memo.blocked?-1.2f:-3.1f):(good?-5.8f:-2.7f);
        }
        for(int b=0;b<2;b++){
            int cell=z.pose[b^i]/4,xx=cell%9;
            for(int c:{10,11,19,31,33,52,16,49})add(cell==c);
            add(xx<=2);add(xx>=6);add(cell>=46);add(xx==4);
            add(memo.total[b][2]>0);add(memo.total[b][4]>0);add(memo.total[b][4]>1);
            add(memo.total[b][5]>.9f);
        }

        while(used<368)add(0);
        // Estimate which station a cook is currently approaching, then compare three steps of traffic.
        int dest=-1,minimum=100;
        auto offer=[&](int c,int bias){
            if(c<0||r[c].d>=90)return;
            int score=r[c].d*2+bias;
            if(score<minimum)minimum=score,dest=c;
        };
        if(mate==9)offer(17,0);
        if(mate==3||mate==5){
            for(int u=0;u<2;u++){
                int hot=z.stage[u];
                if(mate==3&&hot>20)offer(design[u],hot-21);
                if(mate==5&&hot<=20)offer(design[u],hot/2);
            }
        }
        if(mate==1){
            if(need>0)offer(9,0);
            if(busy&&hand!=5)offer(61,l/2-6);
            for(int c=0;c<length;c++){
                int v=z.stock[c];
                if(v==9)offer(c,-35);
                if(v==3&&need)offer(c,-3);
                if(v==5&&busy&&hand!=5)offer(c,l/2-7);
            }
        }
        int future[4]={q};
        for(int a=1;a<=3;a++){
            int u=future[a-1];
            future[a]=dest<0?adj[u][q%4]:adj[u][paths(u)[dest].first];
        }
        for(int a=0;a<12;a++){
            int c=target[a],v=s,cross=0,front=0,through=0;
            if(c<0||p[c].d>=90){for(int x=0;x<4;x++)add(0);continue;}
            for(int b=1;b<=3;b++){
                int u=adj[v][paths(v)[c].first];
                if(u/4==future[b]/4)cross++;
                if(u/4==future[b-1]/4&&v/4==future[b]/4)front++;
                if(u/4==q/4)through++;
                v=u;
            }
            add(cross>0);add(front>0);add(through>0);add(c==dest);
        }
        for(int c:{9,61,6,32,17,12,21,30,39,14})add(c==dest);
        add(memo.hold[1]>35);add(memo.hold[1]>70);
        add(memo.total[1][5]>1);add(memo.total[1][3]>1);
        add(memo.total[1][0]>memo.total[1][2]+2);
        add(memo.total[1][1]>memo.total[1][3]+2);
        add(memo.total[1][2]>2*memo.total[1][4]+3);
        add((q/4>=47&&q/4<=51)&&memo.still[1]>=4);
        add((s/4>=47&&s/4<=51)&&memo.still[0]>=4);
        add(future[1]/4==s/4);add(future[2]/4==s/4);add(future[3]/4==s/4);
        for(int a=0;a<4;a++){
            add(adj[s][a]/4==future[1]/4);
            add(adj[s][a]/4==future[2]/4);
        }
        return used;
    }
    int action(const World&z,int i,int t,int option,int span){
        int s=z.pose[i],q=z.pose[i^1];
        if(option==12){
            int opt=4,price=-1;
            for(int a=0;a<4;a++){
                int c=adj[s][a]/4;if(c==s/4||c==q/4)continue;
                int v=5*edgecount(c)+(a+t/6)%4+(c!=adj[q][q%4]/4)*4;
                if(v>price)opt=a,price=v;
            }
            return opt;
        }
        if(option>=13)return option==13?4:option-14;
        int c=target[option];
        if(c<0)return -1;
        if((option>=6||option==1)&&intent[option]!=z.stock[c])return -1;
        if(option>=3&&option<=4&&((z.stage[option-3]>20)!=(z.hand[i]==3)))return -1;
        int a=step25(s,q,c,memo.blocked,memo.jam,memo.still[1]);
        if(a==5&&option>=3&&option<5&&z.hand[i]==5&&z.stage[option-3]>0)return 4;
        return a;
    }
    bool interrupt(const World&x,const World&z,int i,int a,int span,int option){
        if(option>=12||a>=4||memo.blocked||x.hand[i]!=z.hand[i]||x.hand[i^1]!=z.hand[i^1]||span>=6)return true;
        for(int j=0;j<n_pots;j++)if((x.stage[j]<=20)!=(z.stage[j]<=20))return true;
        return false;
    }
    int partner(const World&z,int j,int t,int k){
        int s=z.pose[j],q=z.pose[j^1],h=z.hand[j],g=z.hand[j^1],a=4;
        auto p=paths(s);
        int d=100,cold=0,hot=23;
        for(int n=0;n<n_pots;n++){
            cold=max(cold,z.stage[n]);hot=min(hot,z.stage[n]);
        }
        auto consider=[&](int c,int penalty){
            if(c<0||p[c].d>=90)return;
            int v=2*p[c].d+penalty;
            if(v<d)d=v,a=p[c].first;
        };
        if(h==9)consider(near25(s,pass,npass),0);
        else if(h==1){
            if(cold>20)consider(near25(s,food,nfood),k%4);
            if(hot<=20&&g!=5)consider(near25(s,dish,ndish),k>4?(hot-9)*2:-2*(k%4));
            for(int c=0;c<length;c++){
                int v=z.stock[c];
                if(v==9)consider(c,-30);
                if(v==3&&cold>20)consider(c,-3);
                if(v==5&&hot<=20&&g!=5)consider(c,-4);
            }
        }else{
            for(int n=0;n<n_pots;n++){
                int v=z.stage[n];
                if(h==3&&v>20)consider(design[n],(v-21)*(k%3));
                if(h==5&&v<=20)consider(design[n],v/(k%3+1));
            }
            if(d==100)for(int c=0;c<length;c++)if(board[c]==2&&!z.stock[c])consider(c,0);
        }
        float noise=.018f+.023f*(k%4);
        if(d==100)noise+=.12f;
        if(adj[s][a]/4==q/4){a=4;noise+=.26f;}
        return rand25()<noise?rg()%5:a;
    }
};
EXEC25(NIN,80,48,NA,16,Canto)

using forkmemory=Canto;


struct Recall26{
    int cells[64]={}, repeats[64][64]={},last=-1;
    short used[64][64][6]={};
    int seen_action(const World&z,int i,int t,const Canto&m,int before,int cfg){
        int mode=cfg%10,window=cfg/10%10,flip=cfg/100%10,side=cfg/1000%10;
        int s=z.pose[i],q=z.pose[i^1],c=s/4,d=q/4;
        if(!m.empty){memset(this,0,sizeof(*this));last=-1;}
        int n=repeats[c][d]++, count=cells[c]++;
        int req[]={38,26,30,36,44,52,60,68,78,94};
        int act=before;
        bool gate=d==47||d==48||d==49||d==50||d==51;
        bool anchor=(m.memo.still[1]>=3);
        bool permit[]={true,n>=3,count>=4,m.memo.blocked>=3,m.memo.hold[1]>=24,n>=2&&m.memo.still[1]>=2,gate&&anchor,anchor,n>=2,n>=3&&m.memo.hold[1]>18};
        bool allow=permit[flip]&&m.empty>=req[window]&&before!=5;
        if(side==1)allow&=t%3==0;
        if(side==2)allow&=t%2==0;
        if(side==3)allow&=t%8<3;
        if(side==4)allow&=count>=3;
        if(side==5)allow&=used[c][d][before]>1;
        if(side==6)allow&=m.memo.hold[0]>=14;
        int best=999;
        if(allow&&mode){
            for(int a=0;a<5;a++){
                int e=adj[s][a]/4;
                if(e==c&&a!=4&&mode!=7)continue;
                int r=used[c][d][a]*6+cells[e]+(a==before?-2:0)+2*(e==last);
                if(mode==1)r+=e==d?2:e==c?3:0;
                if(mode==2)r+=e==d?-5:e==c?8:0;
                if(mode==3)r+=e==d?-17:e==c?8:0;
                if(mode==4)r+=e==d?-5:e==c?-10:0;
                if(mode==5)r+=e==d?11:e==c?-6:0;
                if(mode==6)r+=e==d?9:e==c?4:0;
                if(mode==7)r+=3*(e==c);
                if(mode==8)r+=e==d?5:((a+t/7)%4)*4;
                if(mode==9)r+=e==d?-2:e==c?5:2*(abs(e%9-d%9)+abs(e/9-d/9));
                if(r<best)best=r,act=a;
            }
        }
        last=c;
        used[c][d][act]++;
        return act;
    }
};
// Offline counterfactual evaluation: keep identical random uniforms and positions, then fork both agents.
static bool equivalent(const World& z,const int16_t*f,int i){
    return z.pose[i]==f[0]&&z.pose[1-i]==f[1]&&z.hand[i]==f[2]&&z.hand[1-i]==f[3]&&z.stage[0]==f[4]&&z.stage[1]==f[5];
}
PUBLIC int resume25(int nrow,const int16_t*info,const float*uniforms,const int16_t*trace,const Fn*policy,int16_t*result,int16_t*out,int config){
    n=1;
    int norm=0;
    for(int b=0;b<nrow;b++){
        const auto info25=info+3*b;
        int i=info25[0],j=1-i,k=info25[1],fork=info25[2];
        const auto orig=trace+24*400*b;
        int v[2];v[i]=orig[0];v[j]=orig[1];
        reset24(v);
        int pick=-1,began=0,decisions=0,zero=0,score=0,miss=0,poor=0;
        int jams=0,cold=0,run=0,stuck=0,twice=0;
        Recall26 record;forkmemory mem;mem.initialize(all[0],i);
        for(int t=0;t<400;t++){
            const auto f=orig+t*24;
            auto z=all[0];
            int a=f[6];
            if(t<=fork&&!equivalent(z,f,i))return -(t+1);
            if(t>=fork){
                a=pick<0?-1:mem.action(z,i,t,pick,t-began);
                if(a<0){
                    float x[NIN+16],h[NA];int used=mem.features(z,i,t,x,h);
                    if(used>NIN)return -1010;
                    fill(x+used,x+NIN,0.f);
                    pick=policy->choose(x,h,0,true);
                    if(config>0 && ((stuck>=3&&stuck%4==3)||cold>=28&&cold%5==3||twice>=7&&t%5==0)){
                        int last=pick;
                        h[pick]-=100.f;int alt=policy->choose(x,h,0,true);
                        if(h[alt]>-40.f)pick=alt;
                    }
                    began=t;a=mem.action(z,i,t,pick,0);decisions++;
                    if(a<0)a=4;
                }
            }
            if(t>=fork&&config>1){
                int alt=record.seen_action(z,i,t,mem,a,config);
                if(alt!=a)a=alt,pick=-1;
            }
            float u=uniforms[400*b+t];
            int r=peers[k].sample(z,t,1.f,j,u);
            if(t<fork&&f[7]!=r)miss++;
            if(t<fork)r=f[7];
            B actions[2],raw[2][NF];
            actions[i]=a;actions[j]=r;
            move24(actions,raw[0]);
            mem.note(z,all[0],i,a,t+1);
            if(t>=fork&&mem.interrupt(z,all[0],i,a,t+1-began,pick))pick=-1;
            score+=raw[0][5]+raw[1][5];
            jams+=raw[i][8];
            twice=raw[i][8]?twice+1:0;
            stuck=all[0].pose[i]==z.pose[i]&&all[0].hand[i]==z.hand[i]?stuck+1:0;
            bool act=raw[0][2]||raw[1][2]||raw[0][4]||raw[1][4]||raw[0][5]||raw[1][5];
            cold=act?0:cold+1;
            poor+=cold>=34;run=max(run,cold);
            if(out){auto y=out+(400*b+t)*4;y[0]=a;y[1]=r;y[2]=score;y[3]=pick;}
        }
        auto ptr=result+6*b;ptr[0]=score;ptr[1]=decisions;ptr[2]=miss;ptr[3]=jams;ptr[4]=poor;ptr[5]=run;
        norm+=miss;
    }
    return norm;
}
