// A role-symmetric predictive state for a teammate. Every input is observable at decision time.
namespace almanac {
using namespace pier;
constexpr int F=256;
CF float clip(int value,int denom){return max(-denom,min(denom,value))/float(denom);}
CF void fields(const int*g,const Scene&z,float*x){
    for(int j=0;j<F;j++)x[j]=0.f;
    int q=z.p[1],s=z.p[0],v=z.h[1],u=z.h[0],w=g[0];
    int a=q/4,b=s/4,dx=b%w-a%w,dy=b/w-a/w,md=abs(dx)+abs(dy);
    x[index(v)]=1.f;x[4+index(u)]=1.f;
    x[8+q%4]=1.f;x[12+s%4]=1.f;
    x[16]=clip(dx,6);x[17]=clip(dy,6);x[18]=md<=2;x[19]=md==1;
    x[20]=q/4%w*.125f;x[21]=q/4/w*.125f;x[22]=s/4%w*.125f;x[23]=s/4/w*.125f;
    x[24]=z.role;x[25]=z.t>365;x[26]=clip(400-z.t,44);x[27]=clip(z.dry,30);
    x[28]=clip(z.amount[3],3);x[29]=clip(z.amount[5],2);x[30]=z.amount[9]>0;x[31]=clip(z.t,120);
    int needs=0;
    for(int j=0;j<2;j++){
        int t=z.timer[j];float*f=x+32+12*j;
        f[0]=t==23;f[1]=t==22;f[2]=t==21;f[3]=t<=20;f[4]=t==0;
        f[5]=clip(t,20);f[6]=t<7;f[7]=t<13;
        f[8]=clip(t-dist(g,q,g[j+3])+1,8);f[9]=clip(t-dist(g,s,g[j+3])+1,8);
        f[10]=clip(z.pots[1][j],6);f[11]=clip(z.pots[1][2+j],3);
        needs+=max(0,t-20);
    }
    x[56]=needs==0;x[57]=needs==1;x[58]=needs>=4;x[59]=min(z.timer[0],z.timer[1])<=20;
    x[60]=clip(z.still[1],6);x[61]=clip(z.hold[1],11);x[62]=clip(z.quiet[1],22);x[63]=clip(z.still[0],6);
    for(int j=0;j<5;j++){
        int c=g[1+j],link=walk(g,q,c),d=link&127,own=dist(g,s,c);
        int act=first(link),after=go(g,q,act)/4;
        float*f=x+64+16*j;
        f[act]=1.f;f[6]=clip(d,15);f[7]=clip(d-own,7);f[8]=d==1;f[9]=d==2;f[10]=d<=4;
        f[11]=act==q%4;f[12]=after==b;f[13]=after==go(g,s,s%4)/4;
        f[14]=cell(g,q)==c;f[15]=cell(g,s)==c;
    }
    for(int k=0;k<4;k++){
        float*f=x+144+10*k;int p=go(g,q,k),c=p/4,adj=a+g[11+k],key=type(g,adj);
        f[0]=c!=a;f[1]=c==b;f[2]=c==z.prior[1];f[3]=c==go(g,s,s%4)/4;
        f[4]=g[100+c]*.25f;f[5]=key==6;f[6]=z.stock[adj]!=0;
        f[7]=key==3||key==4;f[8]=key<=2;f[9]=clip(abs(c%w-b%w)+abs(c/w-b/w)-md,1);
    }
    for(int j=0;j<4;j++)if(z.actionLog[j])x[184+j*10+z.actionLog[j]-1]=1;
    for(int j=0;j<8;j++){
        x[224+j]=clip(z.count[1][j],5);
        x[232+j]=z.since[1][j]?clip(z.t-z.since[1][j],28):1.25f;
    }
    for(int j=0;j<2;j++)if(z.recent[1][j])x[240+8*j+z.recent[1][j]-1]=1.f;
}
} // namespace almanac

