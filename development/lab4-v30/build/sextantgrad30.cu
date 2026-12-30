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
    float score[6],belief[6],top=-1.e10f,total=0.f,entropy=0.f;
    sextant::prices(y,h,score,belief);
    int best=0;
    for(int j=0;j<6;j++){score[j]*=eta;top=fmaxf(score[j],top);if(score[j]>score[best])best=j;}
    for(int j=0;j<6;j++)total+=expf(score[j]-top);
    float norm=top+logf(total);
    for(int j=0;j<6;j++)entropy-=expf(score[j]-norm)*(score[j]-norm);
    float lp=score[action]-norm,ratio=expf(lp)/fmaxf(1.e-8f,z[1]);
    float adv=z[3],obj=z[1]<0.f?adv:((ratio>1.f+ppo&&adv>0.f)||(ratio<1.f-ppo&&adv<0.f))?0.f:adv*ratio;
    // Forecast is fit by a proper scoring rule, never by encouraging the actor to
    // hallucinate easy teammates. Stop its gradient in the actor expectation.
    int peer=int(z[2]);
    for(int j=0;j<6;j++){
        float p=expf(score[j]-norm);
        d[j]=eta*(obj*(p-(j==action))+ent*p*(score[j]-norm+entropy))/n;
        for(int b=0;b<6;b++)d[28+6*b+j]=.82f*belief[b]*d[j];
        d[6+j]=aux*(belief[j]-(peer==j))/n;
    }
    float err=y[16]-z[4];
    d[16]=coeff*fminf(1.f,fmaxf(-1.f,err))/n;
    d[17+peer]=coeff*.77f*fminf(1.f,fmaxf(-1.f,y[17+peer]+err))/n;
    // Predict four coarse time bins for the next food hand-in.
    float peak=-1.e8f,den=0.f;
    for(int k=0;k<4;k++)peak=fmaxf(peak,y[12+k]);
    for(int k=0;k<4;k++)den+=expf(y[12+k]-peak);
    for(int k=0;k<4;k++)d[12+k]=aux*.45f*(expf(y[12+k]-peak)/den-(int(z[7])/2==k))/n;
    int ev=int(z[5]);int label=ev==0||ev==6?0:ev==1?1:ev==2?2:ev==3||ev==4?3:4;
    peak=-1.e8f;den=0.f;
    for(int k=0;k<5;k++)peak=fmaxf(peak,y[23+k]);
    for(int k=0;k<5;k++)den+=expf(y[23+k]-peak);
    for(int k=0;k<5;k++)d[23+k]=aux*.51f*(expf(y[23+k]-peak)/den-(label==k))/n;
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
