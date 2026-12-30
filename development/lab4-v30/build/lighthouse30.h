// Frozen recurrent encoder. A single game maintains two exponentially weighted histories.
namespace lighthouse {
using namespace pier;
constexpr int AUG=256, NFULL=1664;
struct Params{
    float A[256][128],a[128],B[128][64],b[64],C[192][96],c[96],D[96][64],d[64];
};
CF void context(float *dst,const float *mem,const float *feat,const float *deep,const float *logits,int j){
    if(j<64)dst[j]=mem[j];
    if(j<96)dst[64+j]=deep[j];
    if(j<32)dst[224+j]=feat[j];
    if(j<64){
        int a=j<6?0:j<19?6:j<32?19:j<40?32:j<48?40:j<54?48:j<60?54:60;
        int b=j<6?6:j<19?19:j<32?32:j<40?40:j<48?48:j<54?54:j<60?60:64;
        float high=logits[a];
        for(int u=a+1;u<b;u++)high=fmaxf(high,logits[u]);
        float den=0;
        for(int u=a;u<b;u++)den+=expf(logits[u]-high);
        dst[j+160]=expf(logits[j]-high)/den;
    }
}
#ifndef __CUDACC__
static Params forecast;
struct Memory {
    float hist[64]={},out[256];
    void update(const int*g,const Scene&z){
        float field[256],x[192],buf[64],deep[96],y[64];
        almanac::fields(g,z,field);
        auto &p=forecast;
        memcpy(x,p.a,sizeof p.a);
        for(int u=0;u<256;u++)if(field[u]!=0){
            float a=nearbyintf(64.f*field[u])*.015625f;
            for(int k=0;k<128;k++)x[k]+=a*p.A[u][k];
        }
        memcpy(buf,p.b,sizeof buf);
        for(int u=0;u<128;u++){
            x[u]=tanhf(x[u]);
            for(int k=0;k<64;k++)buf[k]+=x[u]*p.B[u][k];
        }
        for(int u=0;u<64;u++){
            float r=u<32?.19f:.03125f;
            x[u+128]=hist[u]=(1.f-r)*hist[u]+r*tanhf(buf[u]);
        }
        memcpy(deep,p.c,sizeof deep);
        for(int u=0;u<192;u++)for(int k=0;k<96;k++)deep[k]+=x[u]*p.C[u][k];
        memcpy(y,p.d,sizeof y);
        for(int u=0;u<96;u++){
            deep[u]=tanhf(deep[u]);
            for(int k=0;k<64;k++)y[k]+=deep[u]*p.D[u][k];
        }
        for(int j=0;j<96;j++)context(out,hist,x,deep,y,j);
    }
};
#endif
} // namespace lighthouse

