// Conditional route choice. A manager selects a station; a second distribution
// chooses how to enter its corridor, including yielding to a loaded partner.
namespace strait {
using namespace pier;
constexpr int F=1088,NS=1312,NC=144,QUEUE=1040,BASE=1200;
CF int mag(int x){return x<0?-x:x;}
CF int gap(int w,int a,int b){return mag(a/w-b/w)+mag(a%w-b%w);}
CF int degree(const int*g,int f){
    int n=0;
    for(int d=0;d<4;d++)n+=type(g,f+g[11+d])==7;
    return n;
}
CF int pending(const int*g,Scene&z){return z.macro>=0&&gap(g[0],z.p[0]/4,z.p[1]/4)>4;}
CF void describe(const int*g,Scene&z,float*x,float*h,int*dest){
    jun::describe(g,z,x,h,dest);
    for(int j=896;j<F;j++)x[j]=0.f;
    for(int j=QUEUE;j<NS;j++)h[j]=0.f;
    int s=z.p[0],q=z.p[1],me=s/4,peer=q/4;
    int w=g[0],range=gap(w,me,peer),near=go(g,q,q%4)/4,keep=z.macro;
    int loaded=z.h[1],target=loaded==9?g[5]:loaded==1?g[1]:
          (dist(g,q,g[3])+4*(loaded==5?z.timer[0]>20:z.timer[0]<=20)<=
           dist(g,q,g[4])+4*(loaded==5?z.timer[1]>20:z.timer[1]<=20)?g[3]:g[4]);
    int towards=go(g,q,first(walk(g,q,target)))/4;
    int passages=degree(g,me),other=degree(g,peer);
    for(int a=0;a<5;a++){
        int u=go(g,s,a),f=u/4;
        float*r=h+QUEUE+32*a;
        int exit=degree(g,f),d=gap(w,f,peer);
        r[0]=1.f;r[1]=a==4;r[2]=f==peer;r[3]=f==near;r[4]=f==towards;
        r[5]=f==z.prior[1];r[6]=f==z.prior[0];r[7]=a==s%4;
        r[8]=d==1;r[9]=d==2;r[10]=d>range;r[11]=d<range;
        r[12]=gap(w,f,near)==1;r[13]=gap(w,f,towards)==1;
        r[14]=exit==1;r[15]=exit==2;r[16]=exit>=3;r[17]=.5f*(exit-passages);
        r[18]=f==peer&&near==me;r[19]=f==towards&&loaded==9;
        r[20]=f==near&&z.still[1]>=2;r[21]=f==near&&loaded==5;
        r[22]=f==peer&&z.blocked[0]>0;r[23]=f==peer&&z.still[1]>1;
        r[24]=f==near&&loaded==3;r[25]=f==towards&&loaded==3;
        r[26]=f==towards&&loaded==5;r[27]=f==towards&&other<=2;
        r[28]=f==me;r[29]=f==peer&&other==1;r[30]=a==(q%4^1);r[31]=a==q%4;
        for(int j=0;j<32;j++)x[896+a*32+j]=r[j];
    }
    if(keep>=0)x[1056+keep]=1.f;
    x[1072]=keep>=0;x[1073]=range==1;x[1074]=range==2;x[1075]=range==3;x[1076]=range==4;
    x[1077]=passages*.25f;x[1078]=other*.25f;x[1079]=near==me;x[1080]=towards==me;
    x[1081]=z.blocked[0]>0;x[1082]=z.still[1]>2;x[1083]=z.h[0]==9;
    x[1084]=z.h[1]==9;x[1085]=z.still[0]>2;x[1086]=z.stagnant>=3;x[1087]=range>4;
    int original=z.goal;
    for(int j=0;j<16;j++){
        float*r=h+BASE+6*j;
        for(int a=0;a<6;a++)r[a]=-100.f;
        if(keep>=0?j!=keep:h[j]<-40.f)continue;
        int c=keep>=0?original:dest[j];
        z.macro=j;z.goal=c;
        int prior=z.action(g);
        r[prior]=0.f;
        if(c<0||j==13||j==14||prior>=4||range>4)continue;
        int route=walk(g,s,c),d=route&127;
        if(d<=1||d>=90)continue;
        int firstCell=go(g,s,prior)/4;
        bool threat=firstCell==peer||firstCell==near||firstCell==towards||z.blocked[0]>0;
        for(int a=0;a<4;a++)if(a!=prior){
            int u=go(g,s,a),f=u/4;
            if(f==me||f==peer)continue;
            int loss=dist(g,u,c)+1-d;
            if(loss>0&&(!threat||range>2||loss>2))continue;
            r[a]=-.79f-.96f*loss-.38f*(f==near)-.3f*(f==z.prior[0]);
        }
        if(threat&&range<=2&&z.still[0]<2&&z.blocked[0]<2&&z.still[1]<3)
            r[4]=-2.04f-.49f*(z.h[0]==9);
    }
    z.macro=keep;z.goal=original;
}
CF float score(const float*y,const float*h,int option,int a){
    const float*r=h+BASE+option*6;
    float v=r[a];
    if(v<-42.f||a==5)return v;
    float z=0.f;
    for(int k=0;k<32;k++)z+=h[QUEUE+32*a+k]*y[102+k];
    return v+y[96+a]+.29f*z;
}
CF int greedy(const float*y,const float*h,int option){
    int a=0;float v=-1.e8f;
    for(int k=0;k<6;k++){float x=score(y,h,option,k);if(x>v)a=k,v=x;}
    return a;
}
}

