// Counterfactual learners can practice with camera-plane PPO, location-based
// imitation, or station-menu choices. The simulated teammates stay in training.
namespace mingle {
using namespace pier;
constexpr int AUX=PAD+L*T*L;
constexpr int NW=81*26*96+96+96*96+96+96*6+6;
CF int lookup(const int*g,int s,int c){return g[AUX+s*L+c];}
CF int cost(const int*g,int s,int c){return lookup(g,s,c)&127;}
CF void collect(const int*g,const Scene&z,int kind,float*features,int*menu){
    int s=z.p[1],q=z.p[0],v=z.h[1],u=z.h[0],w=g[0];
    float*f=features;
    *f++=1-z.role;*f++=0;*f++=0;*f++=g[346];*f++=z.t>365;
    for(int r=0;r<2;r++){
        int a=z.h[1-r];*f++=a==1;*f++=a==3;*f++=a==5;*f++=a==9;
    }
    int hi=max(z.timer[0],z.timer[1]),lo=min(z.timer[0],z.timer[1]);
    int count=z.amount[3],dishes=z.amount[5],soup=z.amount[9],total=count+dishes+soup;
    int full=0,need=0;
    for(int j=0;j<2;j++){
        int t=z.timer[j^g[347]];
        *f++=t==0;*f++=t==21;*f++=t==22;*f++=t==23;*f++=t<=20;*f++=min(20,t)*.05f;
        need+=max(0,t-20);full+=t<=20;
    }
    *f++=count/3.f;
    if(kind!=1)*f++=count>=2;
    *f++=dishes>0;*f++=soup>0;*f++=total/(kind==1?4.f:5.f);*f++=hi>20;*f++=lo<=20;
    if(kind!=1){
        *f++=0;*f++=0;*f++=0;*f++=count+int(u==3)>=need;
        *f++=.5f*full;*f++=u==1;*f++=need/6.f;*f++=lo/23.f;
    }
    for(int a=0;a<4;a++)*f++=go(g,s,a)/4==q/4;
    for(int a=0;a<4;a++)*f++=go(g,s,a)/4!=s/4;
    if(kind==1)for(int a=0;a<4;a++)*f++=(s%4==a);
    for(int a=0;a<6;a++)menu[a]=a;
    int best[16],which[16];double rank[16];
    for(int j=0;j<16;j++)best[j]=1<<25,which[j]=-1;
    int trip[2]={99,99};
    for(int c=0;c<g[10];c++){
        int key=type(g,c);
        if(key==7)continue;
        int binding=lookup(g,s,c),d=kind==3?(binding>>10)&2047:(binding&127)*10;
        if(d>=880)continue;
        int first=-1,n=1;
        if(key==1)first=0;
        else if(key==2)first=1;
        else if(key==5)first=2;
        else if(key==6){
            int it=z.stock[c];
            first=it?(it==3?3:it==5?4:5):6;
        }else if(key==3||key==4){
            bool cook=z.timer[key-3]<=20;
            first=kind==1?(cook?10:8):(cook?12:9);
            n=kind==1?2:cook?4:3;
        }
        if(first<0)continue;
        for(int j=first;j<first+n;j++){
            int a=d*10;
            if(key==3||key==4){
                int t=z.timer[key-3];
                if(kind==1){
                    if(j==9)a+=500*(t-21);
                    if(j==10)a=max(a,(t+1)*100)+12*t;
                }else{
                    if(j==10)a+=500*(t-21);
                    if(j==11)a+=700*(t-21)+g[348+key-3];
                    if(j==13)a+=20*t;
                    if(j==14)a+=10*t;
                    if(j==15)a+=100*max(0,t+1-(binding&127))+10*t;
                }
            }
            if(kind!=1&&j>=10){
                int t=z.timer[key-3];
                volatile double start=kind==3?d*.1:(d/10);
                volatile double wait=0.;
                if(j==10)wait=5*(t-21);
                if(j==11)wait=7*(t-21)+reinterpret_cast<const double*>(g+350)[key-3];
                if(j==13)wait=.2*t;
                if(j==14)wait=.1*t;
                if(j==15)wait=max(0,t+1-(binding&127))+.1*t;
                double value=start+wait;
                if(which[j]<0||value<rank[j])rank[j]=value,which[j]=c;
            }else if(a<best[j])best[j]=a,which[j]=c;
        }
        if(kind!=1&&full&&(first==1||first==4)){
            for(int l=0;l<2;l++)if(z.timer[l]<=20){
                int travel=g[AUX+L*T+2*c+l];
                trip[0]=min(trip[0],cost(g,s,c)+travel);
                trip[1]=min(trip[1],cost(g,q,c)+travel);
            }
        }
    }
    for(int j=0;j<(kind==1?12:16);j++){
        int c=which[j];
        int link=c<0?0:lookup(g,s,c);
        int a=c<0?-1:(kind==3?link>>21:(link>>7)&7);
        float d=c<0?0.f:(kind==3?((link>>10)&2047)*.1f:float(link&127));
        *f++=a>=0;*f++=d/12.f;
        if(kind==1){
            *f++=c>=0&&j>=10?lo*.05f:0.f;
            for(int m=0;m<6;m++)*f++=a==m;
        }else{
            *f++=a==5;*f++=a>=0&&a<4&&go(g,s,a)/4==q/4;menu[6+j]=a;
        }
    }
    if(kind!=1)for(int j=0;j<2;j++){
        *f++=min(20,trip[j])*.05f;*f++=trip[j]<=lo;*f++=trip[j]+5<=lo;
    }
}
#ifdef __CUDACC__
CF void player(const int*g,const Scene&z,const float*w,float temp,float uniform,int*result){
    __shared__ float x[151],y[80],h[48],l[22];
    __shared__ int a[22];
    int kind=int(w[0])-4096;
    float noise=w[1];
    int j=threadIdx.x;
    if(!j)collect(g,z,kind,x,a);
    __syncthreads();
    const float*A=w+8,*b=A+151*80,*B=b+80,*r=B+80*48,*C=r+48,*d=C+48*22;
    if(j<80){
        float v=b[j];
        for(int k=0;k<(kind==1?151:118);k++)v+=x[k]*A[k*80+j];
        y[j]=fmaxf(0.f,v);
    }
    __syncthreads();
    if(j<48){
        float v=r[j];
        for(int k=0;k<80;k++)v+=y[k]*B[k*48+j];
        h[j]=fmaxf(0.f,v);
    }
    __syncthreads();
    int count=kind==1?6:22;
    if(j<count){
        float v=d[j];
        for(int k=0;k<48;k++)v+=h[k]*C[k*22+j];
        if(kind!=1){
            if(j<6&&j!=4)v-=2.7f;
            if(a[j]<0)v=-1.e8f;
        }
        l[j]=v;
    }
    __syncthreads();
    if(!j){
        if(uniform<noise){*result=min(4,int(5.f*uniform/noise));return;}
        float top=-1.e9f;
        for(int k=0;k<count;k++)top=fmaxf(top,l[k]);
        float t=0.f;
        for(int k=0;k<count;k++){t+=expf((l[k]-top)/(w[2]*temp));l[k]=t;}
        float u=(uniform-noise)*t/(1.f-noise);
        int k=0;
        while(k<count-1&&u>=l[k])k++;
        *result=a[k]<0?4:a[k];
    }
}
#endif
}

