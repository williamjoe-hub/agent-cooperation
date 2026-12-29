// Offline simulation of rotated policy votes. No native code is shipped.
#include "transit27.cpp"
namespace altview {
struct Council{
    int n=0;
    Fn team[16];
    void assign(int nv,const int*order,const int*sign,const int*acts,const Fn*input){
        assert(nv<=16);n=nv;
        for(int i=0;i<nv;i++){
            Fn&v=team[i];v=*input;
            for(int p=0;p<NIN;p++)
                for(int k=0;k<80;k++)v.A[order[p]][k]=sign[p]*input->A[p][k];
            for(int k=0;k<18;k++){
                v.c[k]=input->c[acts[k]];
                for(int h=0;h<48;h++)v.C[h][k]=input->C[h][acts[k]];
            }
            order+=NIN;sign+=NIN;acts+=18;
        }
    }
    int choose(const float*x,const float*h,float draw,bool greedy)const{
        float avg[NA]={};
        for(int i=0;i<n;i++){
            auto&p=team[i];
            float a[80],z[48];
            memcpy(a,p.a,sizeof a);memcpy(z,p.b,sizeof z);
            for(int j=0;j<NIN;j++)if(x[j])for(int k=0;k<80;k++)a[k]+=x[j]*p.A[j][k];
            for(int j=0;j<80;j++){float w=tanhf(a[j]);for(int k=0;k<48;k++)z[k]+=w*p.B[j][k];}
            for(int j=0;j<48;j++){float w=tanhf(z[j]);for(int k=0;k<NA;k++)avg[k]+=w*p.C[j][k];}
            for(int j=0;j<NA;j++)avg[j]+=p.c[j];
        }
        float best=-1.e20f;int opt=0;
        for(int j=0;j<NA;j++)if(avg[j]+n*h[j]>best){opt=j;best=avg[j]+n*h[j];}
        return opt;
    }
};
Council committee;
#define Fn Council
#define equivalent equivalentRef27
#define resume25 resumeRef27
#include "resume25.h"
#undef resume25
#undef Fn
}
PUBLIC const void* forms27(int nv,const int*ord,const int*sgn,const int*act,const Fn*net){
    auto w=&altview::committee;
    w->assign(nv,ord,sgn,act,net);return w;
}

