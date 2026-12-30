// Exact geometry of each stance at a pot. Equivalent Python decoder uses cached BFS.
namespace Portico {
using namespace pier;
struct Face {int u,d,turn,serve;};
struct List {Face f[4];int count;};
static List routes[T][2];
static void build(const int*g){
    for(int s=0;s<T;s++){
        routes[s][0].count=routes[s][1].count=0;
        if(type(g,s/4)!=7)continue;
        int seen[T]={},step[T],queue[T],n=1;
        seen[s]=1;step[s]=5;queue[0]=s;
        for(int i=0;i<n;i++){
            int x=queue[i],c=cell(g,x);
            for(int j=0;j<2;j++)if(c==g[3+j]){
                auto &q=routes[s][j];
                q.f[q.count++]={x,seen[x],step[x],dist(g,x,g[5])};
            }
            for(int a=0;a<4;a++){
                int y=go(g,x,a);
                if(!seen[y]){seen[y]=seen[x]+1;step[y]=x==s?a:step[x];queue[n++]=y;}
            }
        }
    }
}
static int intervene(const int*g,const Scene&z,int a,int mode){
    if(mode<2||z.h[0]!=5||z.macro<2||z.macro>3||z.blocked[0]||a==5)return a;
    const int s=z.p[0],q=z.p[1],index=z.macro-2,timer=z.timer[index];
    if(timer>20||z.goal!=g[3+index])return a;
    auto &faces=routes[s][index];if(faces.count<2)return a;
    const auto &d=faces.f[0];
    int start=max(d.d,timer+1)+d.serve;
    int best=start,action=a;
    int w=g[0];int gap=abs(s/4/w-q/4/w)+abs(s/4%w-q/4%w);
    if((mode==3||mode==4||mode==7)&&gap<=2)return a;
    if((mode==5||mode==6)&&z.h[1]==5)return a;
    if(mode==8&&timer<3)return a;
    for(int j=1;j<faces.count;j++){
        auto &r=faces.f[j];
        int cost=max(timer+1,r.d)+r.serve;
        if(cost>=best||((mode==4||mode==6||mode==9)&&cost>start-2))continue;
        if((mode==3||mode==5||mode==7)&&r.d>max(d.d,timer+1)+(mode==7))continue;
        int next=go(g,s,r.turn)/4;
        if(next==q/4||r.u/4==q/4)continue;
        if(r.turn<4&&next==go(g,q,q%4)/4&&gap<=2)continue;
        if(mode!=10&&next==z.prior[0]&&next!=s/4)continue;
        best=cost;action=r.turn;
    }
    return action;
}
}
