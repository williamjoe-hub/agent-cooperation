// Earliest service time in the one-cook, two-pot exchange relaxation.
#include <unordered_map>
using namespace std;
constexpr int slots26[]={9,0,61,6,32,17,12,21,30,39};
static int strategy26=0;
static unordered_map<uint32_t,int> score26;
struct Solo26{
    int s,h,p,q,w,n;
    int apply(int a,Solo26&l)const{
        int c=slots26[a];if(!c)return 999;
        int b=a>=6?1<<(a-6):0,moveh=1,v=w,r=n;
        if(h==1){
            if(c==61){if(min(p,q)>20)return 999;moveh=5;}
            else{
                if(max(p,q)<=20)return 999;
                if(b){if(!(w&b)||s/4%9<=2)return 999;v^=b;}
                else if(c!=9)return 999;
                moveh=3;
            }
        }else if(h==3){
            if(b){if(w&b||s/4%9>2)return 999;v|=b;}
            else if(c==32){if(q<=20)return 999;}
            else if(c==6){if(p<=20)return 999;}
            else return 999;
        }else if(h==5){
            if(c==32){if(q>20)return 999;}
            else if(c==6){if(p>20)return 999;}
            else return 999;
            moveh=9;
        }else{
            if(c!=17)return 999;
            r--;
        }
        Route route=paths(s)[c];
        int dt=route.d;
        if(h==5)dt=max(dt,(c==6?p:q)+1);
        auto next=[&](int u,int key){
            if(c==key)return h==5?23:u==21?19:u-1;
            return u>20?u:max(u-dt,0);
        };
        l={route.end,moveh,next(p,6),next(q,32),v,r};
        return dt;
    }
    int value()const{
        if(n<=0)return 0;
        uint32_t key=s|(h<<8)|(p<<12)|(q<<17)|(w<<22)|(n<<26);
        auto it=score26.find(key);
        if(it!=score26.end())return it->second;
        int best=999;
        for(int a=0;a<10;a++){
            Solo26 l;int t=apply(a,l);
            if(t<999)best=min(best,t+l.value());
        }
        if(score26.size()<300000)score26.emplace(key,best);
        return best;
    }
};
inline void guide26(const World&z,int i,int t,const Memo&memo,int empty,int failure,float*h){
    int v=strategy26;
    if(!v)return;
    int gate=v/1000%10,depth=v/100%10,style=v/10%10;
    float strength=float(v%10)*1.15f;
    int s=z.pose[i],q=z.pose[1-i],u=z.hand[i];
    if(gate==1&&memo.total[1][3]>=1)return;
    if(gate==2&&(memo.total[1][3]>=1||memo.total[1][2]>=2))return;
    if(gate==3&&memo.total[1][2]+memo.total[1][3]>=1)return;
    if(gate==4&&empty<27)return;
    if(gate==5&&memo.total[1][2]+memo.total[1][3]>=2&&empty<35)return;
    if(style&1&&(memo.blocked||memo.jam||empty>=34))return;
    int w=0;for(int a=0;a<4;a++)if(z.stock[12+a*9]==3)w|=1<<a;
    int n=min(max(1,depth),max(1,(400-t)/59+1));int eta[10];int best=999;
    for(;n>0;n--){
        Solo26 a{s,u,z.stage[0],z.stage[1],w,n};
        for(int j=0;j<10;j++){
            if(h[j]<-40.f){eta[j]=999;continue;}
            Solo26 l;int dt=a.apply(j,l);
            if(dt>=999){eta[j]=999;continue;}
            int price=dt+l.value();
            if(style&2){
                int obst=q/4,goal=l.s/4;
                if(obst==goal)price+=min(28,2+memo.still[1]+3*memo.blocked);
                if(memo.blocked&&adj[s][paths(s)[slots26[j]].first]/4==obst)price+=6;
            }
            eta[j]=price;best=min(best,price);
        }
        if(best<=400-t||n==1)break;
    }
    if(best>=999)return;
    for(int j=0;j<10;j++)if(eta[j]<999){
        if(eta[j]==best)h[j]+=strength;
        else if(style&4)h[j]+=strength*max(-.3f,1.f-.15f*(eta[j]-best));
    }
}

