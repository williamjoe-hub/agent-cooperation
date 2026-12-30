// A forecast of the next two used shelves and the delay modulates each option.
// Only the auxiliary loss sees the actual future, including during sampling.
namespace banyan {
CF void simplex(const float*y,float*p){
    float m=y[0];
    for(int a=1;a<8;a++)m=max(m,y[a]);
    float total=0;
    for(int a=0;a<8;a++){p[a]=expf(y[a]-m);total+=p[a];}
    for(int a=0;a<8;a++)p[a]/=total;
}
CF void gate(const float*y,float*f){
    float u[8],v[8],r[8],s[8];
    simplex(y+96,u);simplex(y+104,v);simplex(y+112,r);simplex(y+120,s);
    const float speed=r[0]+r[1]+r[2]+.36f*r[3]-r[5]*.31f-r[6]*.55f-r[7];
    float wants=s[1]+s[4]-s[0]-s[3];
    for(int k=0;k<16;k++){
        f[k]=k<7?u[k]+.41f*v[k]-.16f:wants;
        f[k+16]=speed;
    }
}
CF void apply(float*y){
    float f[32];gate(y,f);
    for(int k=0;k<16;k++)y[k]+=f[k]*y[128+k]+f[16+k]*y[144+k];
}
}
