#include "online26.h"
namespace path26 {
PUBLIC int play26(int seed,int nrun,int greedy,const int*init,const int*peer,const float*temps,
        const Head*net,float*obs,float*prior,float*roll,int*counts){
    gen24.seed(seed);n=1;int used=0;
    for(int j=0;j<nrun;j++){
        reset24(init+2*j);int t=0,i=j%2,q=peer[j],start=used;
        Memory m;
        while(t<400){
            float*f=obs+X*used,*h=prior+A*used,*y=roll+NY*used;
            Paths d;
            int size=info(all[0],i,t,m,d,f,h);
            if(size>X)return -size;
            int opt=net->act(f,h,random24(),greedy);
            Job job=d.plan[opt];
            m.prevTarget=job.c;m.prevOpt=opt;
            int begin=t;
            fill(y,y+NY,0.f);y[0]=opt;y[1]=t;y[2]=j;y[3]=q;
            while(t<400){
                World z=all[0];
                int a=ctrl(z,i,t,m,job,opt,t-begin);
                if(a<0){if(t>begin)break;a=escape24(z,i,m,t,true);}
                B pair[2],evt[2][NF];pair[i]=a;
                int b=4;
                if(q>=0)b=peers[q].sample(z,t,temps[j],1-i,random24());
                else if(q==-2)b=gen24()%5;
                else if(q==-3&&random24()<.135f)b=gen24()%5;
                pair[i^1]=b;
                move24(pair,evt[0]);
                m.note(z,all[0],i,a);t++;
                for(int side=0;side<2;side++){
                    auto v=evt[i^side];int id=5+4*side;
                    y[id]+=v[2];y[id+1]+=v[3];y[id+2]+=v[4];y[id+3]+=v[5];
                }
                y[13]+=evt[i][7];y[14]+=evt[i][8];y[15]+=evt[i][6];
                if(restart(z,all[0],m,i,a,job,opt,t-begin))break;
            }
            y[4]=t-begin;used++;
        }
        counts[j]=used-start;
    }
    return used;
}
PUBLIC void eval26(int nrun,const Head*net,const int*init,const float*u,int*data,unsigned char*actions){
    n=1;
    float x[X],h[A];
    for(int k=0;k<nrun;k++){
        auto a=init+4*k;int i=a[0],p=a[1];
        reset24(a+2);
        int*tally=data+k*20;
        fill(tally,tally+20,0);
        Memory m;int opt=-1,prev=-99;Job job;
        for(int t=0;t<400;t++){
            World z=all[0];
            int r=opt<0?-1:ctrl(z,i,t,m,job,opt,t-prev);
            if(r<0){
                Paths d;
                int size=info(z,i,t,m,d,x,h);
                if(size>X){tally[0]=-size;return;}
                opt=net->act(x,h,0.f,true);job=d.plan[opt];
                m.prevOpt=opt;m.prevTarget=job.c;prev=t;
                r=ctrl(z,i,t,m,job,opt,0);
                if(r<0)r=escape24(z,i,m,t,true);
                tally[min(9,opt+1)]++;
            }
            int b=peers[p].sample(all[0],t,1.f,1-i,u[k*400+t]);
            B pair[2],evt[2][NF];pair[i]=r;pair[1-i]=b;
            if(actions)actions[k*400+t]=r*6+b;
            move24(pair,evt[0]);
            m.note(z,all[0],i,r);
            tally[0]+=evt[0][5]+evt[1][5];
            for(int s=0;s<2;s++){
                int j=s^i;
                for(int e=0;e<4;e++)tally[10+s*4+e]+=evt[j][2+e];
                tally[18+s]+=evt[j][8];
            }
            if(restart(z,all[0],m,i,r,job,opt,t-prev+1))opt=-1;
        }
    }
}
}

