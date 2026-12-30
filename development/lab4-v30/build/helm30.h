// Steering is chosen by the learned policy. Task proposals vote on primitive actions.
// All features can be reconstructed from observations and the last action.
namespace helm{
using namespace pier;
constexpr int FEAT=1024,NH=128,NH2=96,OUT=48,PR=40;
CF float cap(float x){return max(-1.f,min(1.f,x));}
CF bool legal(const int*g,const Scene&z,int a){
    if(a<4)return go(g,z.p[0],a)!=z.p[0];
    if(a==4)return true;
    int c=cell(g,z.p[0]),k=type(g,c),u=z.h[0],v=z.h[1];
    if(k==1||k==2)return u==1;
    if(k==3||k==4){
        int n=z.timer[k-3];
        if(u==3&&n>20)return true;
        if(u==5&&n==0)return true;
        return z.role==1&&u==3&&n==0&&v==5&&cell(g,z.p[1])==c;
    }
    if(k==5)return u==9;
    if(k==6){
        if((u==1)==bool(z.stock[c]))return true;
        return z.role==1&&cell(g,z.p[1])==c&&((u==1)!=(v==1));
    }
    return false;
}
CF void encode(const int*g,Scene&z,float*x,float*h,int*dest){
    z.observe(g,x,h,dest);
    x[80+56+10]=0; // Teammate's intended action is not observed.
    for(int j=640;j<FEAT;j++)x[j]=0;
    for(int j=16;j<PR;j++)h[j]=0;
    int s=z.p[0],q=z.p[1],mine=s/4,other=q/4;
    int near=go(g,q,q%4)/4;
    int u=z.h[0],v=z.h[1],ow=g[0];
    for(int j=0;j<16;j++){
        int c=dest[j];
        h[16+j]=4.f;
        if(c<0&&j!=13&&j!=14)continue;
        int a=j==13?4:j==14?z.aside(g):z.steer(g,c);
        if(!legal(g,z,a))a=4;
        int to=go(g,s,a)/4;
        if(to==near&&to!=other&&to!=mine&&z.blocked[0]){
            int b=c>=0?walk(g,s,c,to):0;
            if(b&&(b&127)<=(dist(g,s,c)+1)&&go(g,s,first(b))/4!=other)a=first(b);
            else a=4;
        }
        float*f=x+640+12*j;
        h[16+j]=float(a);f[a]=1.f;
        f[6]=h[j]>-40;f[7]=cap(.25f*h[j]);
        if(c<0)continue;
        int r=walk(g,s,c),b=walk(g,s,c,other);
        f[8]=first(r)!=a;f[9]=cap(.2f*((b&127)-(r&127)));
        f[10]=((b&127)>=90);
        f[11]=first(walk(g,q,c))==q%4;
    }
    int close=0;int best=999;
    for(int a=0;a<6;a++){
        float *f=x+832+24*a;
        int r=go(g,s,a),c=r/4,face=cell(g,r);
        int dx=c%ow-other%ow,dy=c/ow-other/ow,md=(dx>=0?dx:-dx)+(dy>=0?dy:-dy);
        close|=c==other;
        f[0]=c==other;f[1]=c==near;f[2]=c==mine;f[3]=c==z.prior[0];f[4]=c==z.prior[1];
        f[5]=md==1;f[6]=md==2;f[7]=norm(md);f[8]=g[100+c]*.25f;
        f[9]=face==other;f[10]=face==near;f[11]=legal(g,z,a);
        for(int i=0;i<5;i++){
            int goal=g[1+i];int gap=dist(g,s,goal)-dist(g,r,goal);
            f[12+2*i]=cap(float(gap));f[13+2*i]=face==goal;
        }
        f[22]=type(g,face)==6;f[23]=z.stock[face]!=0;
        float bias=-1.64f;
        if(a<4){
            if(c==mine)bias-=.72f;
            if(c==other)bias-=.42f+.64f*(z.blocked[0]>0);
            if(c==near&&c!=mine)bias-=.39f;
        }else if(a==4)bias=-1.92f;
        else bias=-.87f;
        h[32+a]=f[11]?bias:-80.f;
    }
    int dx=mine%ow-other%ow,dy=mine/ow-other/ow;
    x[976]=cap(dx*.3f);x[977]=cap(dy*.3f);
    if(dx>=-3&&dx<=3)x[978+dx+3]=1;
    if(dy>=-3&&dy<=3)x[985+dy+3]=1;
    x[992]=near==mine;x[993]=close;x[994]=z.role;x[995]=z.hits>0;
    x[996]=z.t<=16;x[997]=z.last[0]==5;x[998]=z.last[0]==4;x[999]=z.quiet[1]>24;
    for(int j=0;j<6;j++)x[1000+j]=z.last[0]==j;
    for(int j=0;j<2;j++){
        int n=z.timer[j];int c=g[3+j];float *f=x+1006+9*j;
        f[0]=n<=20&&n>=1?min(1.f,n*.1f):0;
        f[1]=cap(float(n+1-dist(g,s,c))*.34f);f[2]=cap(float(n+1-dist(g,q,c))*.34f);
        f[3]=dist(g,s,c)==2;f[4]=dist(g,q,c)==2;
        for(int b=0;b<4;b++)f[5+b]=first(walk(g,q,c))==b;
    }
}
// Marginalize all suggested tasks that induce the same primitive move.
// The free-move terms also allow unseen detours and counter interactions.
CF int aggregate(const float*y,const float*h,float*score,float*mass){
    for(int a=0;a<6;a++)mass[a]=h[32+a];
    for(int j=0;j<16;j++){
        int a=int(h[16+j]);mass[a]=max(mass[a],y[j]+h[j]);
    }
    for(int a=0;a<6;a++)score[a]=expf(h[32+a]-mass[a]);
    for(int j=0;j<16;j++){
        int a=int(h[16+j]);score[a]+=expf(y[j]+h[j]-mass[a]);
    }
    int best=0;
    for(int a=0;a<6;a++){
        mass[a]+=logf(score[a]);
        score[a]=mass[a]+y[16+a];
        if(score[a]>score[best])best=a;
    }
    return best;
}
}

