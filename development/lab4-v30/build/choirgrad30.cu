// Actor, value and two partner-prediction losses are fitted jointly.
extern "C" __global__ void learn_gather(const int*ind,const float*raw,float*x,int n){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=n*1792)return;
    x[id]=raw[ind[id/1792]*1792+id%1792];
}
extern "C" __global__ void learn_activate(float* out,const float* bias,int n,int d,int linear){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=n*d)return;
    float v=out[id]+bias[id%d];out[id]=linear?v:tanhf(v);
}
extern "C" __global__ void learn_gradient(const int*ind,const float*pred,const float*hints,const float*target,int n,
                   float eta,float ent,float aux,float coeff,float ppo,float*dy,float*metrics){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=n)return;
    const float*y=pred+id*288,*h=hints+ind[id]*transit::STRIDE,*z=target+id*8;
    float *d=dy+id*288;
    int move=int(z[0]);
    bool rank=z[7]>1.5f;
    choir::Mix m;m.run(y,h,rank?1.f:eta);
    int best=m.pick(0);
    float lp=logf(fmaxf(1.e-9f,m.p[move])),el=0.f;
    for(int a=0;a<6;a++)el+=m.p[a]*logf(fmaxf(1.e-9f,m.p[a]));
    float adv=z[3],ratio=m.p[move]/fmaxf(z[1],1.e-9f);
    float obj=((ratio>1.f+ppo&&adv>0.f)||(ratio<1.f-ppo&&adv<0.f))?0.f:adv*ratio;
    float g[6];
    for(int a=0;a<6;a++)g[a]=(obj*(m.p[a]-(a==move))+ent*m.p[a]*(logf(fmaxf(1.e-9f,m.p[a]))-el))/n;
    if(rank){
        int ref=int(z[1]);float prior=z[5];
        float delta=lp-logf(fmaxf(1.e-9f,m.p[ref]))-prior-adv;
        float grad=.32f*fminf(1.52f,fmaxf(-1.52f,delta))*z[6]/(n*(1.f+.113f*prior*prior));
        for(int j=0;j<6;j++)g[j]=grad*((j==move)-(j==ref));
        coeff=0.f;aux=0.f;
    }
    m.backward(g,rank?1.f:eta,d);
    for(int j=0;j<32;j++){
        float grad=0.f;
        for(int a=0;a<5;a++)grad+=d[96+a]*h[strait::QUEUE+32*a+j];
        d[102+j]=.29f*grad;
    }
    for(int j=134;j<192;j++)d[j]=0.f;
    float de=y[16]-z[4];
    d[16]=coeff*fminf(1.f,fmaxf(-1.f,de))/n;
    if(metrics){
        atomicAdd(metrics,float(move==best)/n);
        atomicAdd(metrics+1,(-lp)/n);
        atomicAdd(metrics+2,(-el)/n);
        atomicAdd(metrics+3,de*de/n);
        atomicAdd(metrics+4,(ratio-1.f-logf(fmaxf(ratio,1e-8f)))/n);
    }
    for(int m=0;m<2;m++){
        int start=m?25:17,count=m?6:8;
        float a=-1.e8f;
        for(int j=0;j<count;j++)a=fmaxf(a,y[j+start]);
        float sum=0;
        for(int j=0;j<count;j++)sum+=expf(y[j+start]-a);
        for(int j=0;j<count;j++)d[j+start]=aux*(m?.31f:1.f)*(expf(y[j+start]-a)/sum-(j==(int)z[5+m]))/n;
    }
    d[31]=0;
    // Predict specific targets, their delay and the following event. All these
    // labels affect gradients only; no realized future is used as an input.
    if(z[7]<0.f){
        int key=int(-z[7]-1.f);
        int start=144;
        for(int j=0;j<4;j++){
            int count=j==0||j==2?13:j==1?7:6;
            int label=key%count;key/=count;
            float a=-1.e8f;
            for(int k=0;k<count;k++)a=fmaxf(a,y[k+start]);
            float total=0;
            for(int k=0;k<count;k++)total+=expf(y[k+start]-a);
            float coeff0=aux*(j==0?1.18f:j==1?.47f:j==2?.72f:.40f);
            for(int k=0;k<count;k++)d[k+start]=coeff0*(expf(y[k+start]-a)/total-(k==label))/n;
            start+=count;
        }
    }
    // Stop-gradient on the forecast itself to keep probabilities calibrated.
    float gating[4];odyssey::gate(gating,y);
    for(int q=0;q<4;q++)for(int j=0;j<16;j++)d[192+16*q+j]=gating[q]*d[j];
    for(int i=0;i<16;i++){
        float t=0.f;
        for(int r=0;r<16;r++)t+=h[1312+r*16+i]*d[r];
        d[256+i]=.31f*t;
        if(i>5)d[272+i]=0.f;
    }
    for(int j=0;j<jun::Q;j++){
        float total=0;
        for(int r=0;r<16;r++)total+=d[r]*h[16+r*jun::Q+j];
        d[32+j]=.22f*total;
    }
}
extern "C" __global__ void learn_deriv(float*dy,const float*y,int size){
    int q=threadIdx.x+blockIdx.x*blockDim.x;
    if(q<size)dy[q]*=1.f-y[q]*y[q];
}
extern "C" __global__ void learn_bias(float*dest,const float*dy,int n,int d){
    int j=threadIdx.x+blockIdx.x*blockDim.x;if(j>=d)return;
    float u=0;
    for(int i=0;i<n;i++)u+=dy[d*i+j];
    dest[j]=u;
}
extern "C" __global__ void learn_norm(const float*d,float*scale,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float v=i<n?d[i]*d[i]:0.f;
    for(int step=16;step;step>>=1)v+=__shfl_down_sync(0xffffffff,v,step);
    if(!(threadIdx.x&31))atomicAdd(scale,v);
}
extern "C" __global__ void learn_opt(float*x,const float*dx,float*mu,float*v,const float*scale,float*ema,float rate,float weight,float decay,float clip,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    float g=dx[i]*fminf(1.f,clip*rsqrtf(1.e-12f+scale[0]));
    float a=mu[i]=.9f*mu[i]+.1f*g;
    float b=v[i]=.999f*v[i]+.001f*g*g;
    float q=x[i]=x[i]*(1.f-decay)-rate*a/(sqrtf(b)+1.e-7f);
    ema[i]+=weight*(q-ema[i]);
}

extern "C" __global__ void odyssey_project(float*y,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)odyssey::apply(y+i*288);
}
