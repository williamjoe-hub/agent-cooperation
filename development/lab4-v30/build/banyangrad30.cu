// Actor, value and two partner-prediction losses are fitted jointly.
extern "C" __global__ void learn_gather(const int*ind,const float*raw,float*x,int n){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=n*896)return;
    x[id]=raw[ind[id/896]*896+id%896];
}
extern "C" __global__ void learn_activate(float* out,const float* bias,int n,int d){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=n*d)return;
    float v=out[id]+bias[id%d];out[id]=d==160?v:tanhf(v);
}
extern "C" __global__ void learn_gradient(const int*ind,const float*pred,const float*hints,const float*target,int n,
                   float eta,float ent,float aux,float coeff,float ppo,float*dy,float*metrics){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=n)return;
    const float*y=pred+id*160,*h=hints+ind[id]*jun::STRIDE,*z=target+id*8;
    float *d=dy+id*160;int best=0,sel=(int)z[0];
    float m=-1.e12f,sum=0,logit[16],el=0;
    #pragma unroll
    for(int r=0;r<16;r++){
        float a=logit[r]=eta*jun::evaluate(y,h,r);
        if(a>m){m=a;best=r;}
    }
    #pragma unroll
    for(int r=0;r<16;r++)sum+=expf(logit[r]-m);
    float norm=m+logf(sum);
    #pragma unroll
    for(int r=0;r<16;r++)el+=expf(logit[r]-norm)*(logit[r]-norm);
    float old=fmaxf(1.e-8f,z[1]),adv=z[3];
    float ratio=expf(logit[sel]-norm)/old;
    float obj=((ratio>1.f+ppo&&adv>0.f)||(ratio<1.f-ppo&&adv<0.f))?0.f:adv*ratio;
    if(z[7]>0.f)obj=z[7];
    #pragma unroll
    for(int r=0;r<16;r++){
        float p=expf(logit[r]-norm);
        d[r]=eta*(obj*(p-(r==sel))+ent*p*(logit[r]-norm-el))/n;
    }
    float de=y[16]-z[4];
    d[16]=coeff*fminf(1.f,fmaxf(-1.f,de))/n;
    if(metrics){
        atomicAdd(metrics,float(best==sel)/n);
        atomicAdd(metrics+1,(norm-logit[sel])/n);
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
    int code=int(-z[7]-1.f);
    for(int a=0;a<4;a++){
        float prob[8]; int off=96+8*a;
        banyan::simplex(y+off,prob);
        float scale0=aux*(a==0?1.16f:a==1?.73f:a==2?.48f:.84f);
        for(int k=0;k<8;k++)d[off+k]=scale0*(prob[k]-(k==(code&7)))/n;
        code>>=3;
    }
    float f[32];banyan::gate(y,f);
    for(int k=0;k<32;k++)d[128+k]=d[k%16]*f[k];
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
extern "C" __global__ void banyan_adjust(float*y,int n){
    int i=threadIdx.x+blockDim.x*blockIdx.x;
    if(i<n)banyan::apply(y+160*i);
}
