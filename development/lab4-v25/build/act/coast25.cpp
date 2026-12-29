// Geometry-conditioned two-sided transfer policy for 7x7, 7x9, 9x7, and 9x9 kitchens.
#include "partner.h"
constexpr int NIN=304,NA=12;
int shelf[7],pickdist[2][7][3],rows,home[2][3];
PUBLIC void setup25(){
    chart24();rows=length/width-2;
    assert((width==9||width==7)&&(rows==5||rows==7)&&n_pots==2);
    home[0][0]=design[0];home[0][1]=design[1];home[0][2]=pass[0];
    home[1][0]=food[0];home[1][1]=dish[0];home[1][2]=-1;
    for(int k=0;k<rows;k++){
        int c=shelf[k]=(1+k)*width+width/2;
        assert(board[c]==2);
        for(int b=0;b<2;b++){
            int face=(c+(b?-1:1))*4+(b?2:3);
            auto p=paths(face);
            for(int u=0;u<3;u++)pickdist[b][k][u]=home[b][u]<0?0:p[home[b][u]].d;
        }
    }
}
struct Bay{
    Memo memo{};
    int lag[7]={},gets[7][2]={},sends[7][2]={},recent[7]={},side=0,last=-1,grab[7]={},lastpoint=-1;
    int privateHit=0,target[8],items[8],potorder[2];
    void initialize(const World&z,int i){side=z.pose[i]/4%width<width/2;}
    void note(const World&x,const World&z,int i,int a,int t){
        memo.watch(x,z,i,a);last=a;
        int j=1-i,p=x.pose[j],c=p/4+offset[p%4];
        for(int k=0;k<rows;k++){
            lag[k]++;recent[k]=max(recent[k]-1,0);
            if(x.stock[shelf[k]]!=z.stock[shelf[k]])lag[k]=0;
            if(c==shelf[k]&&x.hand[j]!=z.hand[j]){
                if(x.hand[j]==1)gets[k][z.hand[j]==5]++;
                else sends[k][x.hand[j]==5]++;
                recent[k]=22;
            }
        }
        int f=x.pose[i],l=f/4+offset[f%4];
        if(x.hand[i]!=z.hand[i]&&board[l]==2){
            lastpoint=l;
            if(l%width!=width/2)privateHit++;
        }
    }
    int features(const World&z,int i,int t,float*f,float*h){
        int used=0;auto add=[&](float x){f[used++]=x;};
        int j=1-i,hand=z.hand[i],mate=z.hand[j],l=min(z.stage[0],z.stage[1]);
        int wait=0,load=0,need=max(0,z.stage[0]-20)+max(0,z.stage[1]-20);
        auto mine=paths(z.pose[i]);auto theirs=paths(z.pose[j]);
        auto source=side?mine:theirs;auto cook=side?theirs:mine;
        int who[2]={side?j:i,side?i:j};
        add(side);add(t/400.f);add(t>340);add(t>365);add(t>383);add(min(1.f,(400-t)*.03f));
        add(width==7);add(rows==5);
        for(int b=0;b<2;b++){
            int k=who[b],p=z.pose[k],v=p/4;
            add(v/width/8.f);add(min(v%width,width-1-v%width)/4.f);
            for(int d=0;d<4;d++)add(p%4==d);
            for(int w:{1,3,5,9})add(z.hand[k]==w);
        }
        add(source[food[0]].d/12.f);add(source[dish[0]].d/12.f);add(cook[pass[0]].d/12.f);
        auto cycle=[&](int b,int u,int v){
            int x=home[b][u];auto p=b?source:cook;
            return paths(p[x].end)[home[b][v]].d;
        };
        add(cycle(1,0,1)/12.f);
        int keys[2]={};
        for(int u=0;u<2;u++){
            int c=design[u],p=z.stage[u];
            keys[u]=cook[c].d*2+cycle(0,u,2)+(p>20?(p-20)*3:0);
        }
        potorder[0]=keys[1]<keys[0];potorder[1]=1-potorder[0];
        for(int b=0;b<2;b++){
            int u=potorder[b],c=design[u],p=z.stage[u];
            for(int x:{0,21,22,23})add(p==x);
            add(p<=20);add(min(20,p)/20.f);add(p<=6);add(p<=13);add(p<=3);add(max(0,p-20)/3.f);
            add(cook[c].d/12.f);add(cook[c].d>=p);add(cook[c].d<=2);
            add(cycle(0,u,1-u)/12.f);add(cycle(0,u,2)/12.f);add(cycle(0,2,u)/12.f);
        }
        // Each shared slot is indexed by relative usefulness, not its absolute board row.
        int rank[7],value[7];
        for(int k=0;k<rows;k++){
            int c=shelf[k],g=z.stock[c];rank[k]=k;wait+=g==5;load+=g==3;
            int stuff=hand!=1?hand:g?g:mate;
            int next=48;
            for(int b=0;b<2;b++){
                int p=z.stage[b],v=pickdist[0][k][b];
                if(stuff==3&&p>20)next=min(next,v+(p-21)*3);
                if(stuff==5&&p<=20)next=min(next,v+max(0,p-10)/3);
                if(stuff==1)next=min(next,v);
                if(stuff==9)next=pickdist[0][k][2];
            }
            next=min(next,15);
            int obstacle=hand==1?(g?0:70):(g?74:0);
            value[k]=obstacle+4*mine[c].d+next*3+(side?2*theirs[c].d+pickdist[1][k][0]*2:0);
            if(hand==1&&g==5&&l<=8)value[k]-=20;
        }
        for(int k=1;k<rows;k++){
            int u=k;while(u&&value[rank[u]]<value[rank[u-1]])swap(rank[u],rank[u-1]),u--;
        }
        fill(h,h+NA,-80.f);
        fill(target,target+8,-1);fill(items,items+8,0);
        for(int m=0;m<7;m++){
            if(m>=rows){for(int c=0;c<23;c++)add(0);continue;}
            int k=rank[m],c=shelf[k],g=z.stock[c],d=mine[c].d;
            target[m]=c;items[m]=g;
            add(1);for(int x:{0,3,5,9})add(g==x);
            add(min(1.f,lag[k]/27.f));add(lag[k]<4);add(recent[k]/22.f);
            for(int r=0;r<2;r++){
                add(min(1.f,gets[k][r]*25.f/(t+30.f)));
                add(min(1.f,sends[k][r]*25.f/(t+30.f)));
            }
            add(d/10.f);add(theirs[c].d/10.f);add(d<=3);add(theirs[c].d<=3);
            for(int u:potorder)add(pickdist[0][k][u]/11.f);
            add(pickdist[0][k][2]/11.f);add(pickdist[1][k][0]/11.f);add(pickdist[1][k][1]/11.f);
            add(c==lastpoint);add(value[k]*.008f);
            float v=hand==1?(g?(!side?3.6f:-1.85f):(!side?-1.5f:-3.f)):(!g?(side?3.3f:-1.8f):-4.f);
            v-=.43f*d+.28f*m;
            if(!side&&hand==1&&g==3&&need==0)v-=4.6f;
            if(!side&&hand==1&&g==5)v+=l>20?-5.f:l<7?1.45f:0.f;
            if(!side&&hand==1&&g==9)v+=3.3f;
            if(side&&hand==1&&g==3&&need>0)v-=2.f;
            h[m]=hand==9?-80.f:v;
        }
        int best=200;
        for(int c=0;c<length;c++)if(board[c]==2&&c%width!=width/2&&mine[c].d<90){
            int g=z.stock[c],d=mine[c].d;
            if(hand==1?!g:g)continue;
            int cost=d*4;
            if(g==3&&need==0)cost+=42;
            if(g==5&&l>20)cost+=42;
            if(cost<best)best=cost,target[7]=c,items[7]=g;
        }
        add(target[7]!=-1);add(items[7]==3);add(items[7]==5);add(min(best,60)/50.f);add(privateHit!=0);
        if(best<200&&hand!=9)h[7]=(hand==1&&side?-1.85f:hand==1?1.7f:-2.6f)-.1f*best;
        add(wait/2.f);add(load/3.f);add(need/6.f);add(need>0);add(l<=20);
        add(l<=20&&wait==0&&mate!=5);add(max(z.stage[0],z.stage[1])<=20);
        add(max(0,need-load-int(hand==3)-int(mate==3))*.2f);
        for(int b=0;b<2;b++){
            add(min(1.f,memo.hold[b]/24.f));add(memo.hold[b]>=9);add(memo.hold[b]>=19);
            add(min(1.f,memo.still[b]/16.f));add(memo.still[b]>=6);add(memo.still[b]>=15);
            for(int k=0;k<7;k++){
                add(min(1.f,memo.total[b][k]*(k==6?1.5f:14.f)/(t+14.f)));
                add(memo.total[b][k]!=0);
            }
        }
        add(min(1.f,memo.since/32.f));add(memo.since>26);add(memo.since>43);
        for(int a=0;a<6;a++)add(a==last);
        if(side){
            if(hand==1){
                h[8]=2.25f-.22f*mine[food[0]].d-(load>=need&&need>0?1.f:0.f);
                h[9]=(l<=20&&mate!=5&&!wait?3.4f:-1.5f)-.22f*mine[dish[0]].d;
            }
        }else{
            for(int k=0;k<2;k++){
                int b=potorder[k],v=z.stage[b],d=mine[design[b]].d;
                if(hand==3&&v>20)h[8+k]=4.1f-(v-21)*.64f-.34f*d;
                if(hand==5&&v<=20)h[8+k]=4.2f-max(d,v)*.32f;
            }
            if(hand==9)h[10]=4.f;
        }
        if(hand!=9)h[11]=-1.65f;
        return used;
    }
    int action(const World&z,int i,int t,int option,int span){
        if(option==11)return 4;
        int c=option<8?target[option]:home[side][side||option==10?option-8:potorder[option-8]];
        if(c<0)return -1;
        if(option<8&&z.stock[c]!=items[option]&&span)return -1;
        int a=paths(z.pose[i])[c].first;
        if(a==5){
            if(option<8&&bool(z.stock[c])!=(z.hand[i]==1))return 4;
            if(!side&&option>=8&&option<10&&z.hand[i]==5&&z.stage[potorder[option-8]]>0)return 4;
        }
        return a;
    }
    bool interrupt(const World&x,const World&z,int i,int a,int span,int option){
        return option==11||a>=4||x.hand[i]!=z.hand[i]||x.hand[i^1]!=z.hand[i^1]||span>=5;
    }
    int partner(const World&z,int j,int t,int k){
        int s=z.pose[j],h=z.hand[j],a=4;
        auto path=paths(s);
        int cold=max(z.stage[0],z.stage[1]),hot=min(z.stage[0],z.stage[1]);
        int saved=0,cnt=0;
        for(int u=0;u<rows;u++){int c=shelf[u];saved+=z.stock[c]==5;cnt+=z.stock[c]==3;}
        int v=z.hand[1-j];
        if(h==9)a=path[pass[0]].first;
        else if(s/4%width<width/2){
            if(h==1){
                bool plate=hot<=20&&v!=5&&!saved&&(hot<=k%3*6+7||cold<=20||cnt>0);
                if(plate)a=path[dish[0]].first;
                else if(cnt<=k%2+1&&cold>20)a=path[food[0]].first;
            }else{
                int d=100;
                for(int x=0;x<rows;x++)if(!z.stock[shelf[x]]){
                    auto p=path[shelf[x]];int w=p.d+abs(x-(h==3?(k%4+2):k%3))*(k%3);
                    if(w<d)a=p.first,d=w;
                }
            }
        }else{
            int d=100;
            if(h==1){
                for(int x=0;x<rows;x++){
                    int c=shelf[x],g=z.stock[c];
                    if((g==5&&hot<=20)||(g==3&&cold>20)){
                        int v=path[c].d+(g==5?(hot<=k%3*7+7?-6:4):0);
                        if(v<d)d=v,a=path[c].first;
                    }
                }
            }else for(int j=0;j<2;j++){
                int c=design[j],u=z.stage[j];
                if((h==3&&u>20)||(h==5&&u<=20)){
                    int v=path[c].d+(h==5?u/3:3*(u-21));
                    if(v<d)d=v,a=(h==5&&u>0&&path[c].first==5)?4:path[c].first;
                }
            }
        }
        return rand25()<.038f?rg()%5:a;
    }
};
EXEC25(NIN,80,48,NA,16,Bay)
