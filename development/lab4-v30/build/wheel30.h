// Primitive actions in intrinsic cycle coordinates. No option controller or
// previous policy is consulted. Re-index both directions at every observation.
namespace wheel {
using namespace pier;
constexpr int OFF=1680+81*324*81+81*326;
constexpr int DIM=1024,NS=16,NC=64;
CF int shift(int x,int step,int n){return (x+step+n+n)%n;}
CF float cap(int x,int w){return min(w,max(-w,x))*1.f/w;}
CF bool valid(int h,int ty,int item,int heat){
    if(ty<3)return h==1;
    if(ty<=4)return (h==3&&heat>20)||(h==5&&!heat);
    if(ty==5)return h==9;
    return (h==1)==(item>0);
}
struct Trace{
    int turn[2][8],lasttouch[2],approach[2][2],picked[2][2];
    CF void record(const int*g,Scene&z,int s,int q,int u,int v){
        const int*geo=g+OFF;int n=geo[0];
        for(int j=0;j<2;j++){
            int x=j?q:s,y=z.p[j],before=j?v:u;
            int a=geo[32+x/4],b=geo[32+y/4];
            int dir=a==b?0:(shift(a,1,n)==b?1:-1);
            turn[j][(z.t-1)&7]=before!=z.h[j]?2:dir;
            if(dir)approach[j][dir>0]++;
            else if(before!=z.h[j]){
                lasttouch[j]=z.t;
                int c=cell(g,x);
                if(type(g,c)==6)picked[j][before!=1]++;
            }
        }
    }
    CF int view(const int*g,Scene&z,float*x,float*h)const{
        const int*geo=g+OFF;int n=geo[0];
        for(int a=0;a<DIM;a++)x[a]=0;
        for(int a=0;a<NS;a++)h[a]=0;
        int s=z.p[0],q=z.p[1],a=geo[32+s/4],b=geo[32+q/4],distp=shift(b,-a,n);
        int dir=distp*2<=n?1:-1;
        int gap=min(distp,n-distp),v=z.h[0],w=z.h[1],need=z.want(0)+z.want(1);
        int low=min(z.timer[0],z.timer[1]),t=z.t,dt=400-t;
        int busy=z.active(0)+z.active(1);
        x[0]=t*.0025f;x[1]=cap(dt,56);x[2]=(dt<29);x[3]=z.role;
        x[4]=n/24.f;x[5]=n<=10;x[6]=geo[1]>1;x[7]=1.f/n;
        x[8]=gap/12.f;x[9]=gap*2==n;x[10]=gap<=2;x[11]=gap==1;
        x[12]=need/6.f;x[13]=busy*.5f;x[14]=need==1;x[15]=!need;
        x[16]=cap(z.amount[3],3);x[17]=cap(z.amount[5],2);x[18]=z.amount[9]>0;x[19]=cap(z.dry,36);
        x[20]=cap(z.stagnant,6);x[21]=cap(z.blocked[0],4);x[22]=cap(z.hits,t/12+4);x[23]=cap(z.handed,8);
        x[24+gap]=1.f;x[37]=low<=6;x[38]=low<=13;x[39]=low==0;
        for(int p=0;p<2;p++){
            float*r=x+40+12*p;int m=z.timer[p];
            r[0]=m==23;r[1]=m==22;r[2]=m==21;r[3]=m<=20;r[4]=m<=12;r[5]=m<=5;r[6]=!m;
            r[7]=min(20,m)*.05f;r[8]=cap(m+1-dt,14);r[9]=cap(m-z.timer[p^1],18);
            r[10]=cap(z.pots[0][p],5);r[11]=cap(z.pots[1][p],5);
        }
        for(int j=0;j<2;j++){
            int pos=j?b:a,partner=j?a:b,d=j?-dir:dir,p=z.p[j];
            int way=d>0?0:1;
            const int*row=geo+256+64*pos;
            float*r=x+64+64*j;
            r[index(z.h[j])]=1;
            r[4]=p%4==row[way];r[5]=p%4==row[1-way];r[6]=p%4==row[4];r[7]=p%4==row[11];
            r[8]=cap(z.still[j],7);r[9]=cap(z.hold[j],13);r[10]=cap(z.quiet[j],22);r[11]=cap(z.back[j],t/12+3);
            for(int k=0;k<8;k++){
                int age=z.since[j][k];r[12+k]=cap(z.count[j][k],4);
                r[20+k]=min(1.5f,z.count[j][k]*((k==0||k==2||k==5||k==6)?17.f:43.f)/(t+30.f));
                r[28+k]=age?cap(t-age,32):1.25f;
                int change=turn[j][(t+7-k)&7];
                r[36+k]=change==2?2:change*d;
            }
            r[44]=cap(approach[j][1-way]-approach[j][way],t/4+6);
            r[45]=cap(picked[j][0],4);r[46]=cap(picked[j][1],4);r[47]=cap(t-lasttouch[j],22);
            for(int k=0;k<2;k++)if(z.recent[j][k])r[48+8*k+z.recent[j][k]-1]=1;
            for(int k=0;k<5;k++){
                float*f=x+192+160*j+32*k;
                const int*info=row+16+4*k;
                int dp=info[2*way],dr=info[2-2*way],best=min(dp,dr),own=row[36+k];
                int across=best==dp?info[2*way+1]:info[3-2*way];
                const int*other=geo+256+64*partner;
                int rival=other[36+k],diff=rival-own;
                f[0]=cap(dp,20);f[1]=cap(dr,20);f[2]=cap(dp-dr,8);f[3]=dp<=dr;f[4]=dr<=dp;
                f[5]=cap(dp-gap,10);f[6]=cap(dr-(n-gap),10);f[7]=dp<gap;f[8]=dr<n-gap;
                f[9]=dp==gap;f[10]=dr==n-gap;f[11]=p%4==across&&!best;
                f[12]=cap(own,14);f[13]=cap(rival,14);f[14]=cap(diff,7);f[15]=diff>=0;
                f[16+min(8,best)]=1.f;
                f[25]=best==0;f[26]=best==1;f[27]=best==2;
                f[28]=dp==1;f[29]=dr==1;f[30]=dp==2;f[31]=dr==2;
            }
        }
        for(int k=0;k<12;k++){
            int offset=k==11?gap:(k&1)?(k+1)/2:-k/2;
            int loc=shift(a,offset*dir,n);
            const int*row=geo+256+loc*64;
            for(int l=0;l<2;l++){
                int base=2+7*l;
                int ty=row[base],c=row[base+1],stock=z.stock[c],heat=ty==3||ty==4?z.timer[ty-3]:-1;
                float*f=x+512+32*k+16*l;
                f[ty-1]=1.f;
                if(stock)f[5+index(stock)]=1.f;
                f[9]=valid(v,ty,stock,heat);f[10]=valid(w,ty,stock,heat);
                f[11]=row[base+4]>1;f[12]=cap(row[base+4],8);
                f[13]=loc==b;f[14]=c==z.place[0]&&lasttouch[0];f[15]=c==z.place[1]&&lasttouch[1];
            }
        }
        const int*m=geo+256+64*a;int closer=dir<0;
        h[8]=m[closer];h[9]=m[1-closer];h[12]=4;h[13]=dir;
        h[0]=gap==1?-2.35f:0.f;h[1]=0.f;h[4]=-1.5f;
        for(int l=0;l<2;l++){
            int key=2+7*l;int ty=m[key],c=m[key+1],ix=m[key+2],stock=z.stock[c],heat=ty==3||ty==4?z.timer[ty-3]:-1;
            bool facing=(s%4==ix),ok=valid(v,ty,stock,heat),ready=v==5&&heat>0&&heat<=20;
            int across=shift(m[key+3],-a,n),lag=dir<0?(n-across)%n:across;
            float*f=x+896+32*l;
            f[ty-1]=1;f[6]=facing;f[7]=ok;f[8]=ready;f[9]=!ok&&ready&&facing;
            f[10]=cap(lag,16);f[11]=cap(m[key+4],10);f[12]=lag==gap;f[13]=m[key+4]>=2;
            f[14]=cap(m[key+5],12);f[15]=cap(m[key+6],12);
            f[16]=stock==3;f[17]=stock==5;f[18]=stock==9;f[19]=valid(w,ty,stock,heat);
            f[20]=cap(heat,20);f[21]=heat==21;f[22]=heat==22;f[23]=heat==23;f[24]=heat==0;
            f[25]=c==cell(g,q);f[26]=c==z.place[0]&&lasttouch[0];f[27]=c==z.place[1]&&lasttouch[1];
            f[28]=cap(lag-gap,8);f[29]=gap==1;f[30]=z.dry>18;f[31]=z.still[1]>2;
            float bias=ty==5?4.f:ty<=2?(ty==1?(need?.65f:-2.f):(busy?.64f:-1.45f)):
                ty<5?(ready?1.1f:2.12f):v==1?(stock==9?4.1f:.84f):(v==9?-3.21f:-1.8f);
            bool simultaneous=z.role&&c==cell(g,q)&&ty==6&&((w==1)!=(v==1));
            h[10+l]=facing&&ready?4:facing?5:ix;
            if(!ok&&!ready&&!simultaneous)bias=-80.f;
            if(simultaneous&&!ok)bias=-2.41f;
            if(ready&&facing){h[4]=heat<=4?1.91f:-.42f;bias=-80.f;}
            h[l+2]=bias;
        }
        for(int k=0;k<8;k++){
            int u=turn[0][(t+7-k)&7],w0=turn[1][(t+7-k)&7];float*f=x+960+8*k;
            f[u==2?3:1+u*dir]=1;f[4+(w0==2?3:1+w0*dir)]=1;
        }
        return dir;
    }
};
CF int best(const float*y,const float*h){
    int code=0;
    for(int a=1;a<5;a++)if(h[a]+y[a]>h[code]+y[code])code=a;
    return code;
}
}
