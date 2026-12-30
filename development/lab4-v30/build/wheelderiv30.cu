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
