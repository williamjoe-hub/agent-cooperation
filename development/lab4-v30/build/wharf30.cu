// Training: state-conditional response planning for an ensemble of stochastic collaborators.
// Timers are 0..19,21..23. Values at index 20 encode 'one ingredient missing'.
// State = (((own_pose * NP + peer_pose) * 4 + own_hand) * 4 + peer_hand)*NT + timers.
using uq=unsigned long long;
#define K (NT*16)
extern "C" __global__ void first(const float4 *us,const float4 *vs,const float4 *ws,float4 *out,int base,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*24)return;
    int j=i/24+base, a=i%24, row=j/NT, h=row%16;
    int pair=row/16;
    float4 x=us[((pair/NP)*4+(h>>2))*24+a],y=vs[((pair%NP)*4+(h&3))*24+a],z=ws[(j%NT)*24+a];
    out[i]=make_float4(tanhf(x.x+y.x+z.x),tanhf(x.y+y.y+z.y),tanhf(x.z+y.z+z.z),tanhf(x.w+y.w+z.w));
}
extern "C" __global__ void hidden(float *input,const float *bias,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n*96)input[i]=tanhf(input[i]+bias[i%96]);
}
extern "C" __global__ void collect(const float *pred,const float *bias,float *sums,int n,float temp,float weight){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    float v[6],m=-1.e12f,total=0;
    #pragma unroll
    for(int a=0;a<6;a++){v[a]=pred[i*8+a]+bias[a];m=fmaxf(m,v[a]);}
    #pragma unroll
    for(int a=0;a<6;a++){v[a]=expf((v[a]-m)*temp);total+=v[a];}
    #pragma unroll
    for(int a=0;a<6;a++)sums[i*6+a]+=v[a]*(weight/total);
}
extern "C" __global__ void pack(const float *sums,uq *out,int n,float smoothing){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    uq v=0;
    float sum=0,c=0;
    #pragma unroll
    for(int a=0;a<6;a++)sum+=sums[i*6+a];
    #pragma unroll
    for(int a=0;a<5;a++){
        c+=sums[i*6+a]*((1.f-smoothing)/sum)+smoothing*(.2f);
        int t=min(4095,max(0,(int)(c*4095.f+.5f)));
        v|=(uq(t)<<(a*12));
    }
    out[i]=v;
}
__device__ __forceinline__ int cool(int t){return t-(int)(t>0&&t<20);}
__device__ __forceinline__ int age(int t){
#if PT==23
    return cool(t%23)+t/23*23;
#else
    return cool((t/23)%23)*23+cool(t%23)+t/529*529;
#endif
}
// 0 none, 1 onion, 2 dish, 3 counter, 4 delivery, 5/6 pots.
__device__ __forceinline__ float put(int loc,int &v,int &ts,int &start,bool allow,float cost){
    if(loc>=7){
        int stride=loc==7?1:loc==8?3:9;
        int n=(ts/(PT*stride))%3;
        if(v==0&&n){v=n;ts-=n*PT*stride;}
        else if(!n&&v>0&&v<3){ts+=v*PT*stride;v=0;}
        return 0.f;
    }
    if(v==0){
        if(loc==1||loc==2)v=loc;
    }else if(v==3){
        if(loc==4){v=0;return 1.f;}
    }else if(loc>=5){
        int stride=loc==5?1:23;
        int t=loc==5?ts%23:(ts/23)%23;
        if(v==1&&t>=20){ts-=stride;v=0;if(t==20)start+=stride;}
        else if(v==2&&t==0){v=3;ts+=22*stride;}
    }else if(allow&&loc==3){v=0;return -cost;}
    return 0.f;
}
extern "C" __global__ void backup(const float *value,float *next,const int *moves,const int *cells,const int *pen,const uq *probs,
             unsigned char *choice,int n,float discount,float toss,float safe,float tie,float collision,float risk,float hold,float block){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;if(idx>=n)return;
    int pair=idx/K, h=(idx/NT)%16, me=h>>2, mate=h&3;
    int ts=idx%NT, at=h*NT+age(ts);
    uq packed=probs[idx];
    float p[6];int was=0;
    #pragma unroll
    for(int a=0;a<5;a++){int cum=(packed>>(a*12))&4095;p[a]=(cum-was)*(1.f/4095.f);was=cum;}
    p[5]=(4095-was)*(1.f/4095.f);
    for(int b=0;b<6;b++)p[b]*=1.f-hold;
    p[4]+=hold;
    int face=cells[pair],m=face&15,q=(face>>4)&15;
    const int *mv=moves+25*pair;
    int v=mate, t=ts, cooler=0;
    float gift=put(q,v,t,cooler,true,0.f);
    int their=(me*4+v)*NT+age(t)+cooler;
    int u=me,bothT;
#if SECOND
    bothT=t;
    float used=gift+put(m,u,bothT,cooler,toss>=0.f,toss);
#else
    bothT=ts;v=mate;cooler=0;
    float used=put(m,u,bothT,cooler,toss>=0.f,toss);
    used+=put(q,v,bothT,cooler,true,0.f);
#endif
    float extra=discount*value[pair*K+(u*4+v)*NT+age(bothT)+cooler]+used;
    bool both_changed=u!=me;
    u=me;t=ts;cooler=0;
    float reward=put(m,u,t,cooler,toss>=0.f,toss);
    int mine=(u*4+mate)*NT+age(t)+cooler;
    bool interact=u!=me || both_changed || ts!=t;
    float best=-1.e8f,second=-1.e8f;
    int act=4;
    #pragma unroll
    for(int a=0;a<6;a++){
        const int *route=mv+(a==5?20:5*a);
        int offset=a==5?mine:at;
        float exe=0,var=0,ref=value[route[4]+offset];
        unsigned jam=pen[pair*5+min(a,4)];
        #pragma unroll
        for(int b=0;b<5;b++){
           float j=(jam>>(2*b))&3;
           float q=value[route[b]+offset]-j*collision;
           float d=q-ref;
           exe+=p[b]*q;
           var+=p[b]*d*d;
        }
        float self=discount*exe+(a==5?(reward*(1.f-p[5])+extra*p[5]):p[5]*(gift+discount*value[route[4]+their]));
        float rel=(a==5?extra:gift+discount*value[route[4]+their])-discount*ref-(a==5?reward:0);
        float mean=self-discount*ref-(a==5?reward:0);
        float sigma=fmaxf(0.f,var*discount*discount+p[5]*rel*rel-mean*mean);
        self-=risk*(sqrtf(.0001f+sigma)-.01f);
        if(a<4 && ((jam>>10)&1))self-=block;
        if(a==5&&!interact)self=-1.e8f;
        // If the first move cannot beat the runner-up beyond numerical precision, prefer productive work.
        if(a==5&&interact)self+=tie;
        if(a<4&&route[4]==pair*K)self-=safe;
        if(self>best){second=best;best=self;act=a;}
        else second=fmaxf(second,self);
    }
    next[idx]=best;
    if(choice) {
        int gap=max(0,min(31,(int)((best-second)*500.f+.5f)));
        choice[idx]=(unsigned char)((gap<<3)+act);
    }
}
