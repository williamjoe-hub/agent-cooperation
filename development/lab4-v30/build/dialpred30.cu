// One block per episode. A probe at a fork reads the old state without updating it.
extern "C" __global__ void lantern(const int*g,Lane*lanes,const lighthouse::Params*p,float*x,int n,int write){
    int i=blockIdx.x,j=threadIdx.x;if(i>=n)return;
    __shared__ float fields[256],base[192],deep[96],logit[64];
    Lane&cur=lanes[i];
    if(!j)almanac::fields(g,cur.z,fields);
    __syncthreads();
    for(int l=j;l<256;l+=128)fields[l]=nearbyintf(64.f*fields[l])*.015625f;
    __syncthreads();
    float t=p->a[j];
    #pragma unroll 4
    for(int u=0;u<256;u++)t+=fields[u]*p->A[u][j];
    base[j]=tanhf(t);
    __syncthreads();
    if(j<64){
        float v=p->b[j];
        #pragma unroll 4
        for(int u=0;u<128;u++)v+=base[u]*p->B[u][j];
        float r=j<32?.19f:.03125f;
        float val=base[128+j]=(1.f-r)*cur.belief[j]+r*tanhf(v);
        if(write)cur.belief[j]=val;
    }
    __syncthreads();
    if(j<96){
        float v=p->c[j];
        #pragma unroll 4
        for(int u=0;u<192;u++)v+=base[u]*p->C[u][j];
        deep[j]=tanhf(v);
    }
    __syncthreads();
    if(j<64){
        float v=p->d[j];
        #pragma unroll 4
        for(int u=0;u<96;u++)v+=deep[u]*p->D[u][j];
        logit[j]=v;
    }
    __syncthreads();
    lighthouse::context(x+i*lighthouse::NFULL+1408,base+128,base,deep,logit,j);
    // This suffix is constant once activated, so each work style can be folded
    // into a single hidden bias without adding any inference operations.
    if(j<32){
        int style=(cur.contract>0 && cur.z.t>=(cur.contract>>3))?(cur.contract&7):0;
        x[i*lighthouse::NFULL+1632+j]=(style && j<30 && j%5+1==style)?1.375f:0.f;
    }
}

