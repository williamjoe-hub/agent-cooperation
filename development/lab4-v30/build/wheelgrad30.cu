// Actor, value and two partner-prediction losses are fitted jointly.
extern "C" __global__ void learn_gather(const int*ind,const float*raw,float*x,int n){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=n*1024)return;
    x[id]=raw[ind[id/1024]*1024+id%1024];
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
    const float*y=pred+id*64,*h=hints+ind[id]*16,*z=target+id*8;
    float *d=dy+id*64;
    for(int j=0;j<64;j++)d[j]=0.f;
    int action=(int)z[0];
    float score[5],top=-1.e10f,total=0.f,entropy=0.f;
    int best=wheel::best(y,h);
    for(int j=0;j<5;j++){score[j]=eta*(y[j]+h[j]);top=fmaxf(score[j],top);}
    for(int j=0;j<5;j++)total+=expf(score[j]-top);
    float norm=top+logf(total);
    for(int j=0;j<5;j++)entropy-=expf(score[j]-norm)*(score[j]-norm);
    float lp=score[action]-norm,ratio=expf(lp)/fmaxf(1.e-8f,z[1]);
    float adv=z[3],obj=z[1]<0.f?adv:((ratio>1.f+ppo&&adv>0.f)||(ratio<1.f-ppo&&adv<0.f))?0.f:adv*ratio;
    for(int j=0;j<5;j++){
        float p=expf(score[j]-norm);
        d[j]=eta*(obj*(p-(j==action))+ent*p*(score[j]-norm+entropy))/n;
    }
    float err=y[16]-z[4];
    d[16]=coeff*fminf(1.f,fmaxf(-1.f,err))/n;
    // Auxiliary forecasts. Only actions observable in the current episode
    // contribute labels. No labels are provided to the execution model.
    for(int q=0;q<4;q++){
        int offset=24+q*8,label=int(z[q?4+q:2]),count=q?8:5;
        float maxi=-1.e8f,s=0;
        for(int j=0;j<count;j++)maxi=fmaxf(maxi,y[offset+j]);
        for(int j=0;j<count;j++)s+=expf(y[offset+j]-maxi);
        for(int j=0;j<count;j++)d[offset+j]=aux*(q==0?.9f:q==1?.67f:.45f)*(expf(y[offset+j]-maxi)/s-(j==label))/n;
    }
    if(metrics){
        atomicAdd(metrics,float(action==best)/n);atomicAdd(metrics+1,(-lp)/n);
        atomicAdd(metrics+2,entropy/n);atomicAdd(metrics+3,err*err/n);
        if(z[1]>0.f)atomicAdd(metrics+4,(ratio-1.f-logf(fmaxf(ratio,1.e-8f)))/n);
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
