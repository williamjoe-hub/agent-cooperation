// Forecast at inference from the current observation and the running event history.
// Experts depend on predicted tasks only. Realized future tasks are used for the
// forecast losses, never passed to the policy even at training time.
namespace odyssey {
CF void project(float *q,float *r,const float *y) {
    float mx=y[0];
    for(int j=1;j<13;j++)mx=y[j]>mx?y[j]:mx;
    float sum=0.f;
    for(int j=0;j<13;j++){r[j]=expf(.90f*(y[j]-mx));sum+=r[j];}
    for(int k=0;k<4;k++)q[k]=0.f;
    q[0]=(r[1]+r[4]+r[5]+r[6]+r[8]+r[9]-r[0]-r[2]-r[3]-r[7])/sum;
    q[1]=(r[2]+r[4]-r[3]-r[5])/sum;
    q[2]=(r[7]+r[8]+r[9]+r[10]+r[11]-.26f*r[12])/sum;
    q[3]=(r[12]+.40f*r[10]+.40f*r[11]-.33f*(r[0]+r[1]+r[6]))/sum;
}
CF void gate(float *q,const float *y) {
    float u[4],r[13];
    project(q,r,y+144);project(u,r,y+164);
    for(int k=0;k<4;k++)q[k]=.725f*q[k]+.415f*u[k];
}
CF void apply(float *y){
    float q[4];gate(q,y);
    for(int r=0;r<16;r++){
        float adj=0.f;
        for(int k=0;k<4;k++)adj+=q[k]*y[192+16*k+r];
        y[r]+=adj;
    }
}
}
