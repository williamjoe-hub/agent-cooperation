// The Jacobian of log-sum-exp distributes action credit to all supporting tasks.
extern "C" __global__ void learn_gather(const int*ind,const float*raw,float*x,int n){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=n*FEAT)return;
    x[id]=raw[ind[id/FEAT]*FEAT+id%FEAT];
}
extern "C" __global__ void learn_activate(float* out,const float* bias,int n,int d){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=n*d)return;
    float v=out[id]+bias[id%d];out[id]=d==OUT?v:tanhf(v);
}
extern "C" __global__ void learn_gradient(const int*ind,const float*pred,const float*hints,const float*target,int n,
                   float eta,float ent,float aux,float coeff,float ppo,float*dy,float*metrics){
    int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=n)return;
    const float*y=pred+id*OUT,*h=hints+ind[id]*PR,*z=target+id*8;
    float *d=dy+id*OUT;int sel=(int)z[0];
    for(int j=0;j<OUT;j++)d[j]=0;
    float score[6],mass[6];int best=aggregate(y,h,score,mass);
    float m=eta*score[best],sum=0,el=0;
    for(int a=0;a<6;a++){score[a]*=eta;sum+=expf(score[a]-m);}
    float norm=m+logf(sum);
    for(int a=0;a<6;a++)el+=expf(score[a]-norm)*(score[a]-norm);
    float old=fmaxf(1.e-8f,z[1]),adv=z[3],ratio=expf(score[sel]-norm)/old;
    float obj=((ratio>1.f+ppo&&adv>0.f)||(ratio<1.f-ppo&&adv<0.f))?0.f:adv*ratio;
    if(z[7]>0.f)obj=z[7];
    for(int a=0;a<6;a++){
        float p=expf(score[a]-norm);
        d[16+a]=eta*(obj*(p-(a==sel))+ent*p*(score[a]-norm-el))/n;
    }
    int task=int(z[2]);
    float zmax=-1.e6f,tot=0;
    for(int j=0;j<16;j++)zmax=fmaxf(zmax,y[j]+h[j]);
    for(int j=0;j<16;j++)tot+=expf(y[j]+h[j]-zmax);
    for(int j=0;j<16;j++){
        int a=int(h[16+j]);
        d[j]=d[16+a]*expf(y[j]+h[j]-mass[a]);
        if(z[7]>0.f&&task>=0)d[j]+=.26f*(expf(y[j]+h[j]-zmax)/tot-(task==j))/n;
    }
    float de=y[22]-z[4];
    d[22]=coeff*fminf(1.f,fmaxf(-1.f,de))/n;
    if(metrics){
        atomicAdd(metrics,float(best==sel)/n);
        atomicAdd(metrics+1,(norm-score[sel])/n);
        atomicAdd(metrics+2,(-el)/n);atomicAdd(metrics+3,de*de/n);
        atomicAdd(metrics+4,(ratio-1.f-logf(fmaxf(ratio,1e-8f)))/n);
    }
    for(int m=0;m<2;m++){
        int start=m?31:23,count=m?6:8;
        float a=-1.e8f;
        for(int j=0;j<count;j++)a=fmaxf(a,y[j+start]);
        float sum=0;
        for(int j=0;j<count;j++)sum+=expf(y[j+start]-a);
        for(int j=0;j<count;j++)d[j+start]=aux*(m?.51f:1.f)*(expf(y[j+start]-a)/sum-(j==(int)z[5+m]))/n;
    }
}
