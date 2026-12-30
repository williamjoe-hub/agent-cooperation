// Within-episode kernel regression over completed teammate decisions.
// This is also the device-independent reference for the Python submission.
namespace wake {
using namespace pier;
constexpr int CAP=48,DIM=1408;
CF int count(unsigned int u) {
#ifdef __CUDACC__
    return __popc(u);
#else
    return __builtin_popcount(u);
#endif
}
struct Snap { unsigned int context,space; int at,hand; };
struct Memory {
    Snap record[CAP],partial[3];
    int action[CAP],delay[CAP],total,extent,trail[8],n[12],counter[81];
    CF Snap make(const int*g,Scene &z) const {
        int s=z.p[0],q=z.p[1];int n=z.timer[0],m=z.timer[1];
        int slack=min(m,n),need=z.want(0)+z.want(1),b=z.h[1];
        unsigned int context=0;
        for(int i=0;i<2;i++){
            int v=z.timer[i];
            unsigned int a=(v==0)+2*(v<6)+4*(v<13)+8*(v<=20)+16*(v==21)+32*(v==22)+64*(v==23)+128*(v<=20&&v+1<=dist(g,q,g[3+i]));
            context|=a<<(8*i);
        }
        context|=(1u<<index(z.h[0]))<<16;
        context|=((z.amount[3]>0)+2*(z.amount[5]>0)+4*(z.amount[3]>=2)+8*(z.amount[9]>0)+
            16*(slack<10)+32*(slack<=20)+64*(need==0)+128*(need==1)+256*(need>=4)+
            512*(z.still[1]>=3)+1024*(z.hold[1]>=5)+2048*(z.dry>=25))<<20;
        unsigned int space=0;
        for(int i=0;i<5;i++){
            int c=g[1+i],d=dist(g,q,c),r=dist(g,s,c);
            unsigned int chunk=(d<=2)+2*(d<=5)+4*(d<=9)+8*(d+1<r)+16*(d>r+1)+32*(first(walk(g,q,c))==q%4);
            space|=chunk<<(6*i);
        }
        space|=unsigned(z.hold[1]>=9)<<30;
        space|=unsigned(strait::gap(g[0],s/4,q/4)<=2)<<31;
        return Snap{context,space,z.t,b};
    }
    CF void begin(const int*g,Scene &z){
        total=extent=0;
        for(int j=0;j<8;j++)trail[j]=z.p[1];
        for(int j=0;j<12;j++)n[j]=0;
        for(int j=0;j<81;j++)counter[j]=0;
    }
    CF void watch(const int*g,Scene &z){
        int t=z.hold[1];
        if((!t||t==4||t==9)&&extent<3)partial[extent++]=make(g,z);
        trail[z.t&7]=z.p[1];
    }
    CF int finish(const int*g,Scene &z,int q,int old){
        int val=z.h[1];
        if(val==old)return -1;
        int c=cell(g,q),v=type(g,c);
        int a=v==1?0:v==2?1:(v==3||v==4)?(old==3?2:4)+v-3:v==5?6:old==1?(val==3?7:val==5?8:9):(old==3?10:11);
        for(int i=0;i<extent;i++){
            int at=total++%CAP;
            record[at]=partial[i];delay[at]=z.t-partial[i].at;
            action[at]=a;
        }
        extent=0;n[a]++;counter[c]++;
        return a;
    }
    CF void describe(const int*g,Scene &z,float*x,int*dest)const{
        for(int j=1088;j<DIM;j++)x[j]=0;
        Snap key=make(g,z);
        int s=z.p[0],q=z.p[1],v=z.h[1],num=min(total,CAP);
        float full=.30f,close=.18f,similar=.15f;int seen=0;
        for(int j=0;j<num;j++){
            int pos=(total-1-j)%CAP;
            const auto& y=record[pos];
            if(y.hand!=v)continue;
            int delta=count(y.context^key.context),gap=count(y.space^key.space);
            float a=1.f/(1.f+.029f*j);
            float b=a/(1.f+.30f*delta+.16f*gap);
            float c=b/(1.f+.72f*delta+.25f*gap);
            int lag=delay[pos];
            float*f=x+1088+8*action[pos];
            f[0]+=a;f[1]+=b;f[2]+=c;f[3]+=b*min(1.5f,.071f*lag);
            f[4]+=c*(lag<=5);f[5]+=b*(lag>=18);
            f[6]=max(f[6],1.f/(1.f+.17f*(delta+gap)));full+=a;close+=b;similar+=c;seen++;
        }
        for(int a=0;a<12;a++){
            float *f=x+1088+8*a;
            f[0]/=full;f[1]/=close;f[2]/=similar;f[3]/=close;
            f[4]/=similar;f[5]/=close;f[7]=min(1.5f,n[a]*25.f/(z.t+24.f));
        }
        float *last=x+1376;
        last[0]=min(1.f,full*.09f);last[1]=min(1.f,close*.42f);last[2]=min(1.f,similar*.88f);
        last[3]=min(1.f,seen*.05f);last[4]=n[7]>0;last[5]=n[8]>0;last[6]=n[10]>0;last[7]=n[11]>0;
        for(int j=0;j<12;j++){
            int c=dest[j];if(c<0)continue;
            float*f=x+1184+j*16;
            int d=dist(g,q,c),r=dist(g,s,c);
            if(d>=90)continue;
            int delta[3];
            for(int i=0;i<3;i++){
                int t=i==0?1:i==1?3:7;
                int h=trail[max(0,z.t-t)&7];
                delta[i]=dist(g,h,c)-d;
                f[i]=float(delta[i])/t;
                f[i+3]=delta[i]>=max(1,min(t,z.hold[1]))&&z.hold[1]!=0;
            }
            int rival=dist(g,go(g,q,q%4),c);
            int opt=first(walk(g,q,c));
            int block=go(g,q,opt)/4;
            f[6]=rival<d;f[7]=d==1;
            f[8]=block==s/4;f[9]=block==go(g,s,first(walk(g,s,c)))/4;
            f[10]=min(1.f,counter[c]*.33f);
            f[11]=min(1.f,d*.075f);f[12]=signedGap(d-r);
            f[13]=d<=z.hold[1]+1;
            f[14]=z.stock[c]==3;f[15]=z.stock[c]==5;
            if(j<6){
                int y=go(g,q,opt);
                float*p=last+8+j*4;
                p[0]=z.hold[1]>0&&delta[0]>0;
                p[1]=z.hold[1]>=2&&delta[1]>=2;
                p[2]=go(g,y,first(walk(g,y,c)))/4==s/4;
                p[3]=delta[1]>0&&d<r&&z.hold[1]>0;
            }
        }
    }
};
} // namespace wake
