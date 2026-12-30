// Exact path costs for a batch of onion feeds on one or both pots.
// Pose and hand are local; never consult the other agent's action.
namespace transit {
using namespace pier;
constexpr int WIDTH=1792,STRIDE=1568,OFFSET=2153850;
CF const unsigned char* slice(const int*g,int mask,int pose){
    return reinterpret_cast<const unsigned char*>(g+OFFSET)+(mask*324+pose)*16;
}
CF void apply(const int*g,const Scene&z,float *x,float*h,const int*dest){
    float *f=x+1408;
    int mask=0;
    for(int j=0;j<4;j++)if(g[6+j]>=0&&z.stock[g[6+j]]==3)mask|=1<<j;
    int me=z.h[0]==3?16:0,other=z.h[1]==3?16:0;
    auto now=slice(g,mask+me,z.p[0]);
    auto peer=slice(g,mask+other,z.p[1]);
    auto away=slice(g,me,z.p[0]);auto nohelp=slice(g,other,z.p[1]);
    int a=max(0,z.timer[0]-20),b=max(0,z.timer[1]-20);
    for(int i=0;i<16;i++){
        int left=i<6?i+1:i<12?0:1+(i&1);
        int right=i<6?0:i<12?i-5:1+((i-12)>>1);
        f[256+i]=now[i]*(1.f/64.f);
        f[272+i]=peer[i]*(1.f/64.f);
        f[288+i]=(int(away[i])-now[i])*(1.f/24.f);
        f[304+i]=(int(nohelp[i])-peer[i])*(1.f/24.f);
        f[320+i]=(int(now[i])-peer[i])*.05f;
        f[336+i]=left<=a&&right<=b;
        f[352+i]=left<=a+3&&right<=b+3&&now[i]<=381-z.t;
        f[368+i]=left==a&&right==b;
    }
    for(int r=0;r<16;r++){
        int c=dest[r];int next=-1,put=-1,d=0,finish=0;
        if(c>=0&&h[r]>=-40.f&&(z.h[0]==1||me)){
            int path=walk(g,z.p[0],c);
            d=path&127;finish=end(path);
            if(!r&&!me)next=mask+16;
            else if((r==2||r==3)&&me)put=r-2,next=mask;
            else for(int j=0;j<4;j++)if(g[6+j]==c){
                if(!me&&z.stock[c]==3)next=mask-(1<<j)+16;
                else if(me&&!z.stock[c])next=mask+(1<<j);
            }
        }
        const unsigned char*rest=slice(g,max(0,next),finish);
        for(int i=0;i<16;i++){
            float gap=0.f;
            if(next>=0){
                int n=rest[i];
                if(put>=0){
                    int p=6*put;
                    if(i==p)n=0;
                    else if(i>p&&i<p+6)n=rest[i-1];
                    else if(i<12)n=999;
                    else if(!put)n=rest[i==12?6:i==13?12:i==14?7:14];
                    else n=rest[i==12?0:i==13?1:i==14?12:13];
                }
                gap=-min(20,max(0,d+n-int(now[i])))*(1.f/12.f);
            }
            f[16*r+i]=h[1312+16*r+i]=gap;
        }
    }
}
CF float score(const float*y,const float*h,int r){
    float t=0.f;
    for(int i=0;i<16;i++)t+=y[256+i]*h[1312+r*16+i];
    return jun::evaluate(y,h,r)+.31f*t;
}
}
