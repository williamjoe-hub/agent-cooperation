// Matched test with the same starts, role swap and uniforms as real Python double reports.
#include "invent24.cpp"
PUBLIC void eval25(int nrun,const Policy*net,const int*init,const float*u,int*data,unsigned char*actions){
    n=1;
    int buf[6+MAXF];float x[NX],h[NA];
    for(int k=0;k<nrun;k++){
        auto a=init+4*k;int i=a[0],p=a[1];
        reset24(a+2);get24(buf);
        int r=-1,*tally=data+k*20;
        fill(tally,tally+20,0);
        for(int t=0;t<400;t++){
            int out=step25(buf,i,t,r,net,x,h);
            if(out<0){tally[0]=out;return;}
            World prev=all[0];
            r=out%10;int d=peers[p].sample(all[0],t,1.f,1-i,u[k*400+t]);
            B pair[2],evt[2][NF];pair[i]=r;pair[1-i]=d;
            if(actions)actions[k*400+t]=r*6+d;
            move24(pair,evt[0]);
            tally[0]+=evt[0][5]+evt[1][5];
            if(out>=10)tally[out/10]++;
            for(int s=0;s<2;s++){
                int j=s^i;
                for(int e=0;e<4;e++)tally[10+s*4+e]+=evt[j][2+e];
                tally[18+s]+=evt[j][8];
            }
            get24(buf);all[0]=prev;
        }
    }
}
