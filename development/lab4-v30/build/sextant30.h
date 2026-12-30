// Primitive controller with paired, simultaneous action payoffs. No access to partner state.
namespace sextant {
using namespace pier;
CF bool useful(const int*g,const Scene&z,int j,int pose){
    int c=cell(g,pose),d=cell(g,z.p[1-j]),key=type(g,c),u=z.h[j],v=z.h[1-j];
    bool second=(z.role^j);
    if(key==1||key==2)return u==1;
    if(key==3||key==4){
        int v0=z.timer[key-3];
        return (u==3&&v0>20)||(u==5&&!v0)||(second&&u==3&&!v0&&v==5&&d==c);
    }
    if(key==5)return u==9;
    if(key==6)return ((u==1)==bool(z.stock[c]))||(second&&c==d&&(u==1)!=(v==1));
    return false;
}
struct Trace{
    CF void record(const int*g,const Scene&z,int s,int q,int u,int v){}
    CF void view(const int*g,Scene&z,float*x,float*h){
        int dst[16];float bonus[16];
        z.observe(g,x,bonus,dst);
        x[146]=0.f; // Whether an unseen teammate attempted to move is not observable.
        for(int j=640;j<1024;j++)x[j]=0.f;
        for(int j=0;j<16;j++)h[j]=0.f;
        int s=z.p[0],q=z.p[1],w=g[0];
        for(int r=0;r<2;r++){
            int a0=z.p[r],b0=z.p[1-r],a=a0/4,b=b0/4,hand=z.h[r];
            for(int k=0;k<6;k++){
                int ns=go(g,a0,k),v=ns/4;
                float *f=x+640+(r*6+k)*32;
                bool possible=useful(g,z,r,ns);
                bool legal=k<4?(ns!=a0&&(a!=v||possible)):k==4||possible;
                int risk=0;for(int j=0;j<6;j++){
                    int next=go(g,b0,j)/4;
                    if(v==next||(v==b&&a==next))risk|=1<<j;
                }
                int dx=abs(v%w-b%w),dy=abs(v/w-b/w);
                f[0]=legal;f[1]=possible;f[2]=a!=v;f[3]=ns%4==a0%4;
                f[4]=v==b;f[5]=v==z.prior[r];f[6]=v==z.prior[1-r];f[7]=v==go(g,b0,b0%4)/4;
                f[8]=dx+dy==1;f[9]=dx+dy==2;f[10]=norm(dx+dy);f[11]=g[100+v]*.25f;
                float wanted=-1.8f;
                for(int j=0;j<5;j++){
                    int c=dst[j],d0=dist(g,a0,c),d1=k==5&&cell(g,a0)==c?0:dist(g,ns,c);
                    int diff=d0-d1;
                    f[12+j]=max(-1,min(1,diff));
                    f[17+j]=signedGap(d1-dist(g,b0,c));
                    if(diff>0&&!r&&bonus[j]>-40.f)wanted=fmaxf(wanted,.43f*bonus[j]);
                }
                int counter=0,touch=cell(g,ns);
                for(int j=5;j<16;j++){
                    if(dst[j]<0)continue;
                    int c=dst[j],it=z.stock[c],why=it==9?2:it==5?1:it==3?0:3;
                    int d0=dist(g,a0,c),d1=k==5&&cell(g,a0)==c?0:dist(g,ns,c);
                    if(d1<d0){f[22+why]=1.f;if(!r&&bonus[j]>-40.f)wanted=fmaxf(wanted,.4f*bonus[j]-.6f);}
                    if(c==touch)counter=1;
                }
                f[26]=type(g,touch)==6;f[27]=counter;f[28]=z.stock[touch]>0;f[29]=touch==cell(g,b0);
                f[30]=risk!=0;f[31]=k==5&&possible;
                if(!r){
                    float prior=wanted;
                    if(k<4){
                        prior=fmaxf(-.95f,prior);
                        if(v==b)prior-=.28f;
                        if(z.prior[0]==v)prior-=.22f;
                    }
                    if(k==4)prior=hand==5&&min(z.timer[0],z.timer[1])<7?0.f:-1.4f;
                    if(k==5){
                        if(type(g,touch)==6)prior=fmaxf(-1.2f,prior)+.34f;
                        else if(hand==9)prior=4.1f;
                        else prior=fmaxf(prior,.23f)+(hand==1?.40f:1.72f);
                    }
                    h[k]=legal?prior:-80.f;h[k+6]=risk;
                }
            }
        }
        h[12]=z.stagnant;h[13]=z.dry;h[14]=z.blocked[0];
        h[15]=z.h[1]==9?1.72f:z.h[0]==9?.72f:1.22f;
    }
};
CF void prices(const float*y,const float*h,float*logit,float*pred){
    float hi=y[6],den=0.f;
    for(int k=1;k<6;k++)hi=fmaxf(hi,y[6+k]);
    for(int k=0;k<6;k++)den+=(pred[k]=expf(y[6+k]-hi));
    for(int k=0;k<6;k++)pred[k]/=den;
    for(int a=0;a<6;a++){
        int risk=int(h[6+a]);float u=h[a]+y[a];
        for(int b=0;b<6;b++)u+=pred[b]*(.82f*y[28+6*b+a]-h[15]*((risk>>b)&1));
        logit[a]=u;
    }
}
CF int best(const float*y,const float*h){
    float f[6],p[6];prices(y,h,f,p);
    int k=0;for(int j=1;j<6;j++)if(f[j]>f[k])k=j;return k;
}
} // namespace sextant
