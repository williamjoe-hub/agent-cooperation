// Counterfactual orders before closing, against a frozen locally trained partner.
namespace end28 {
using namespace pairs26;
const int D=NIN+72;
using Head=Policy25<D,96,48,18>;
void feature(const World&z,int i,int t,const float*x,const float*h,int best,float*f){
    memcpy(f,x,sizeof(float)*NIN);
    f+=NIN;
    for(int k=0;k<NA;k++){f[k]=best==k;f[k+18]=clamp(h[k],-5.f,5.f)*.2f;}
    int m=36,T=400-t;
    for(int who=0;who<2;who++){
        int s=z.pose[i^who],g=z.hand[i^who];
        auto r=paths(s);
        for(int b=0;b<2;b++){
            int p=design[b],stage=z.stage[b],plate=near25(s,dish,ndish),veg=near25(s,food,nfood);
            int serve=closest[r[p].end][2];
            int collect=g==5?r[p].d:r[plate].d+paths(r[plate].end)[p].d+(g==1?0:3);
            int fill=g==3?r[p].d:r[veg].d+paths(r[veg].end)[p].d+(g==1?0:3);
            int delta=stage>20?fill+20+(stage-21)*7:stage+1;
            int gap=T-max(delta,collect)-serve;
            f[m++]=clamp(gap,-16,16)*.0625f;
            f[m++]=gap>=0;f[m++]=abs(gap)<=3;
            f[m++]=clamp(T-fill-20-serve,-12,12)/12.f;
            f[m++]=clamp(delta-collect,-16,16)*.0625f;
            f[m++]=clamp(T-collect-serve,-16,16)*.0625f;
            f[m++]=serve*.06666667f;f[m++]=r[p].d*.06666667f;
        }
    }
    f[m++]=T*.0125f;f[m++]=T<32;f[m++]=T<18;f[m++]=T<11;
    assert(m==72);
}
float compare(Stepper w,int i,int t,int first,const Fn*net,int q,float temp,float*noise){
    float profit=0.f;
    for(int j=t;j<400;j++){
        int u=j==t?w.force(all[0],i,t,first):w.next(all[0],i,j,net,0.f,true);
        w.one(i,j,u,q,noise[j],temp,profit);
    }
    return profit;
}
PUBLIC int finish28(int seed,int rows,int start,int count,const int*pos,const int*ids,const float*heat,const Fn*net,float*feat,float*values,int*info,int*report){
    n=1;rg.seed(seed);int used=0;
    for(int b=0;b<rows;b++){
        reset24(pos+b*2);int j=b%2,q=ids[b];float noise[400];
        for(float& v:noise)v=rand25();
        Stepper s;s.m.initialize(all[0],j);
        int from=used,after=start+rg()%6;
        bool perturb=rand25()<.26f;
        float total=0.f;
        for(int t=0;t<400;t++){
            int u=s.go(all[0],j,t);
            if(u<0){
                float x[NIN+32],h[NA];
                int nx=s.m.features(all[0],j,t,x,h);assert(nx<=NIN);fill(x+nx,x+NIN,0.f);
                int pick=net->choose(x,h,0,true),real=perturb&&t<start?net->choose(x,h,rand25(),false):pick;
                if(t>=after&&t<398&&used-from<count){
                    int probes[18]={pick},k=1;
                    float hh[NA];memcpy(hh,h,sizeof h);hh[pick]=-1e5f;
                    for(int w=0;w<3;w++){
                        int a=net->choose(x,hh,rand25(),w==0);
                        if(hh[a]<-12.f)break;
                        probes[k++]=a;hh[a]=-1e5f;
                    }
                    for(int w=0;w<6;w++)if(hh[w]>-8.f)probes[k++]=w;
                    if(k>1){
                        World old=all[0];float*va=values+used*NA;fill(va,va+NA,-50.f);
                        feature(old,j,t,x,h,pick,feat+used*D);
                        for(int r=0;r<k;r++){
                            int a=probes[r];va[a]=compare(s,j,t,a,net,q,heat[b],noise);all[0]=old;
                        }
                        info[2*used]=pick;info[2*used+1]=t;
                        if(perturb&&rand25()<.15f)real=probes[rg()%k];
                        after=t+max(1,(397-start)/count-2)+rg()%4;used++;
                    }
                }
                u=s.force(all[0],j,t,real);
            }
            s.one(j,t,u,q,noise[t],heat[b],total);
        }
        report[b]=int(total);
    }
    return used;
}
int advise(const Head *net,const World&z,int i,int t,int base,const float*x,const float*h,int cutoff){
    float f[D],act[96],mid[48],q[19];
    feature(z,i,t,x,h,base,f);
    memcpy(act,net->a,sizeof act);memcpy(mid,net->b,sizeof mid);memcpy(q,net->c,sizeof q);
    for(int j=0;j<D;j++)if(f[j])for(int k=0;k<96;k++)act[k]+=f[j]*net->A[j][k];
    for(int j=0;j<96;j++){float s=tanhf(act[j]);for(int k=0;k<48;k++)mid[k]+=s*net->B[j][k];}
    for(int j=0;j<48;j++){float s=tanhf(mid[j]);for(int k=0;k<NA;k++)q[k]+=s*net->C[j][k];}
    int best=base;float gap=.01f*cutoff;
    for(int k=0;k<NA;k++)if(k!=base&&h[k]>-8.f){
        float gain=q[k]-q[base]-(k>=12?.045f:0.f);
        if(gain>gap){gap=gain;best=k;}
    }
    return best;
}
}
