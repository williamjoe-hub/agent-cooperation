extern "C" __global__ void recall(const int*ix,const signed char*state,float*x,int n){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<n*1664)x[j]=state[ix[j/1664]*1664+j%1664]*(1.f/64.f);
}
__device__ float revenue(const float*t,float step,float span){
    float value=.575f*t[0]+.340f*t[1]+.085f*t[2]-.0012f*t[4]-.00055f*t[5];
    if(step+span>=400.f){
        float a=fminf(1.f,.62f+.45f*(step+span-400.f)/span);
        value+=a*(t[3]-value);
    }
    return value;
}
extern "C" __global__ void diff(const int*ix,const float*truth,const float*response,float*dy,int n,float cap,float horizon){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const float *t=truth+80*ix[i],*z=t+8,*p=response+i*128;float *d=dy+i*128;
    for(int j=0;j<128;j++)d[j]=0;
    float w=1.f/n;
    float old=revenue(z,t[1],horizon);
    for(int j=0;j<9;j++){
        const float *b=z+8*j;
        if(b[0]<-30.f)continue;
        float next=revenue(b,t[1],horizon);
        float delta=next-old;
        float correct=next-revenue(z+(j/3)*24,t[1],horizon);
        float signal[5]={delta,fmaxf(0.f,delta),fminf(0.f,delta),correct,b[2]-z[2]};
        for(int k=0;k<5;k++){
            int h=k*9+j;
            float loss=p[h]-6.f*signal[k];
            d[h]=w*(k==0?1.f:k==3?.62f:k==4?.18f:.305f)*fminf(cap,fmaxf(-cap,loss));
        }
        float prob=.5f+.48f*tanhf(6.f*delta);
        d[45+j]=w*.32f*(1.f/(1.f+expf(-p[45+j]))-prob);
    }
    // The follow-up decisions are unknown at commitment. Predict their most
    // likely task so deployment can reject commitments invalidated by motion.
    for(int k=0;k<3;k++){
        int base=54+24*k,task=int(z[k*24+6]);
        if(task<0||task>=24)continue;
        float m=-1.e9f,sum=0.f;
        for(int j=0;j<24;j++)m=fmaxf(m,p[base+j]);
        for(int j=0;j<24;j++)sum+=expf(p[base+j]-m);
        for(int j=0;j<24;j++)d[base+j]=w*.079f*(expf(p[base+j]-m)/sum-(j==task));
    }
    d[126]=.035f*w*(p[126]-old);
    d[127]=.015f*w*(p[127]-z[7]*.1f);
}
