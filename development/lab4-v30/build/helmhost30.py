from pathlib import Path
root=Path(__file__).resolve().parent
def build():
    f=(root/'piercomp30.cpp').read_text()
    f=f.replace('using Model30=Policy25<640,128,64,31>;',r'''
#include "helm30.h"
namespace helmscore {
struct Model{
    float A[1024][128],a[128],B[128][96],b[96],C[96][48],c[48];
    int choose(const float*x,const float*h,float*score)const{
        float r[128],s[96],y[48],mass[6];
        memcpy(r,a,sizeof r);memcpy(s,b,sizeof s);memcpy(y,c,sizeof y);
        for(int j=0;j<1024;j++){
            if(!x[j])continue;
            for(int k=0;k<128;k++)r[k]+=A[j][k]*x[j];
        }
        for(int j=0;j<128;j++){
            float z=tanhf(r[j]);
            for(int k=0;k<96;k++)s[k]+=B[j][k]*z;
        }
        for(int j=0;j<96;j++){
            float v=tanhf(s[j]);
            for(int k=0;k<48;k++)y[k]+=C[j][k]*v;
        }
        return helm::aggregate(y,h,score,mass);
    }
};
}
using Model30=helmscore::Model;
''')
    a=f.index('            z.observe(g,x+')
    b=f.index('            int u,v,r,h;',a)
    f=f[:a]+'''            helm::encode(g,z,x+1024*n,prior+40*n,cells);
            for(int j=0;j<16;j++)out[n*16+j]=int(prior[n*40+16+j]);
'''+f[b:]
    a=f.index('                if(z.macro<0)')
    b=f.index('            if(view)',a)
    f=f[:a]+'''                float x[1024],h[40],score[6];int cells[16];helm::encode(g,z,x,h,cells);
                int best=fn->choose(x,h,score);choices++;
                if(mix){
                    bool bad=z.stagnant>=2&&z.stagnant%3==2;
                    int v=go(g,z.p[0],best)/4;
                    if((bad||(z.dry>=27&&(z.dry+1)%7==0))&&(mix!=2||z.blocked[0]||v==z.p[0]/4)){
                        score[best]=-80.f;
                        int next=max_element(score,score+6)-score;
                        if(score[next]>-50.f)best=next;
                    }
                }
                a=best;
            }
'''+f[b:]
    (root/'helmhost30.cpp').write_text(f)
if __name__=='__main__':build()
