// Same task-query features for the offline trainer and the CPU replay simulator.
// The previous unit's current intended action and collision flags are never read.
namespace jun {
using namespace pier;
constexpr int Q=64, NFIELDS=896, STRIDE=1040;
CF float cap(int a){return max(-1.4f,min(1.4f,a*.128f));}
CF int viable(const int*g,int p,int c,int b){return walk(g,p,c,b)&127;}
CF void describe(const int*g,Scene&z,float*x,float*aux,int*dest){
    z.observe(g,x,aux,dest);
    x[146]=0.f;
    const int s=z.p[0],q=z.p[1],u=z.h[0],v=z.h[1];
    int peer=q/4,me=s/4;
    int ob=go(g,q,q%4)/4;
    int busy=z.active(0)+z.active(1),need=z.want(0)+z.want(1);
    int low=min(z.timer[0],z.timer[1]);
    for(int a=0;a<16;a++){
        float*r=aux+16+Q*a;
        float*b=x+640+a*16;
        for(int k=0;k<16;k++)b[k]=0.f;
        for(int k=0;k<Q;k++)r[k]=0.f;
        int c=dest[a];
        if(c<0||aux[a]<-40.f){if(a==13||a==14)r[a+41]=1.f;continue;}
        int w=walk(g,s,c),d=w&127,fi=first(w),end0=end(w);
        int wi=walk(g,q,c),di=wi&127,ei=end(wi);
        int step=go(g,s,fi)/4,detour=viable(g,s,c,peer),reverse=viable(g,q,c,me);
        int kind=type(g,c),item=z.stock[c];
        int handed=g[100+c],weight=0,rival=0;
        int delta=0,other=0;
        r[0]=1;r[1]=cap(d-5);r[2]=cap(di-5);r[3]=cap(d-di);
        r[4]=d==1;r[5]=d<=3;r[6]=d>=9;r[7]=d>=14;
        r[8]=di==1;r[9]=di<d;r[10]=fi==5;r[11]=step==ob;
        r[12]=step==peer;r[13]=end0/4==peer;r[14]=ei/4==me;
        r[15]=cap(detour-d);r[16]=detour==90;r[17]=cap(reverse-di);r[18]=reverse==90;
        r[19]=handed*.25f;r[20]=handed==1;r[21]=g[100+step]*.25f;
        r[22]=c==z.lastGoal;r[23]=c==z.place[1];
        r[24]=a==0||item==3;r[25]=a==1||item==5;r[26]=a==4||item==9;
        r[27]=kind==6&&u!=1;r[28]=kind==6&&u==1;r[29]=kind==6&&handed>=2;
        r[30]=kind==3||kind==4;r[31]=fi<4&&fi==q%4;
        r[32]=cap(viable(g,end0,g[1],0)-viable(g,ei,g[1],0));
        r[33]=cap(viable(g,end0,g[2],0)-viable(g,ei,g[2],0));
        r[34]=cap(viable(g,end0,g[5],0)-viable(g,ei,g[5],0));
        r[35]=cap(d+viable(g,end0,g[1],0)-dist(g,s,g[1]));
        r[36]=cap(d+viable(g,end0,g[2],0)-dist(g,s,g[2]));
        for(int j=0;j<2;j++){
            int pot=g[3+j],n=z.timer[j],e=dist(g,end0,pot),l=dist(g,ei,pot);
            int place=37+8*j;
            r[place]=cap(e-5);r[place+1]=cap(l-5);
            r[place+2]=cap(d+e-di-l);
            r[place+3]=cap(dist(g,s,pot)-d-e);
            r[place+4]=cap(dist(g,s,pot)-d-l);
            r[place+5]=cap(d+e-n-1);
            r[place+6]=cap(di+l-n-1);
            r[place+7]=n<=20&&d+e<=n+1;
        }
        if(kind==3||kind==4){
            int n=z.timer[kind-3];int finish=after(g,s,c,g[5]);
            int slack=n<=20?n+1-d:0;
            r[55]=n==21;r[56]=n==22;r[57]=n<=20;r[58]=cap(slack);
            r[59]=cap(z.t+d+max(0,slack)+finish-400);
            r[60]=u==v;r[61]=v==5&&u==3;r[62]=v==3&&u==5;
            r[63]=n<=20?cap(max(d,n+1)-max(di,n+1)):cap(d-di);
        }else{
            r[55]=u==3;r[56]=u==5;r[57]=v==3;r[58]=v==5;
            r[59]=busy==1;r[60]=u==v;r[61]=need==1;r[62]=low<=9;
            r[63]=item==0&&kind==6&&u==3;
        }
        b[0]=r[12];b[1]=r[15];b[2]=r[16];b[3]=r[17];b[4]=r[18];
        b[5]=r[23];b[6]=r[32];b[7]=r[33];b[8]=r[34];
        b[9]=r[38];b[10]=r[46];b[11]=r[39];b[12]=r[47];
        b[13]=r[41];b[14]=r[49];b[15]=r[59];
    }
}
CF float evaluate(const float*y,const float*h,int a){
    float dot=0.f;
    const float*r=h+16+a*Q;
    for(int k=0;k<Q;k++)dot+=y[32+k]*r[k];
    return y[a]+h[a]+.22f*dot;
}
}
