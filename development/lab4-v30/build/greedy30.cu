// Analytic action distribution from the open greedy planner; no access to opponent parameters.
// targets: onion, plate, service, cooker A, cooker B, free counter, stock
__device__ __forceinline__ void attempt(int u,int cost,int &best,int &what){
    if(u<0)return;
    int total=(u>>12)+cost, id=u&4095;
    if(total<best||(total==best&&id<what)){best=total;what=id;}
}
extern "C" __global__ void greedy(const int *options,const int *pen,uq *out,int n,int style,float spill){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;if(idx>=n)return;
    int pair=idx/K, h=(idx/NT)%16, me=h>>2, mate=h&3;
    int ts=idx%NT;
    int t=ts%23, u=PT==23?99:(ts/23)%23,mask=ts/PT;
    bool need=t>=20||(u>=20&&u<23);
    bool busy=t<20||u<20;
    const int *rack=options+((pair%NP)*(NT/PT)+mask)*7;
    int best=99999,a=8;
    if(mate==3)attempt(rack[2],0,best,a);
    else if(mate==1){
        if(t>=20)attempt(rack[3],0,best,a);
        if(u>=20&&u<23)attempt(rack[4],0,best,a);
        if(!need)attempt(rack[5],0,best,a);
    }else if(mate==2){
        if(t<20)attempt(rack[3],t*(style==2?1:2),best,a);
        if(u<20)attempt(rack[4],u*(style==2?1:2),best,a);
        if(!busy)attempt(rack[5],0,best,a);
    }else{
        if(need){attempt(rack[0],10,best,a);attempt(rack[6],0,best,a);}
        if(busy&&me!=2)attempt(rack[1],style==1?-70:-30,best,a);
    }
    if(a!=8)a&=15;
    float e=style==0?.05f:style==1?.035f:.025f;
    int jam=pen[pair*5+4];
    if(a==8){e+=.15f*(1.f-e);a=4;}
    else if(a<4&&((jam>>(2*a))&1)){e+=(style==2?.10f:.25f)*(1.f-e);a=4;}
    e=e+(1.f-e)*spill;
    uq w=0;
    #pragma unroll
    for(int j=0;j<5;j++){
        float q=e*.2f*(j+1)+(a<=j?1.f-e:0.f);
        int v=min(4095,max(0,(int)(q*4095.f+.5f)));
        w|=uq(v)<<(j*12);
    }
    out[idx]=w;
}
