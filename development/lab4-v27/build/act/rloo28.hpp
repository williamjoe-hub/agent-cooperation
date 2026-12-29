// Paired rollouts with identical behavior variates for the independent training partner.
template<int NX,int NA,int Y,class Policy,class Memory> int play28(
        int seed,int batches,int greedy,const int* init,const int* partner,const float* temps,
        const Policy* fn,float*obs,float*hints,float*roll,int*counts){
    int used=0;rg.seed(seed);n=1;
    float noise[2][400];
    bool prefix[2]={};
    int cut[2]={};
    for(int j=0;j<batches;j++){
        if(j%6<2){
            for(float &x:noise[j%2])x=rand25();
            // Draw one common, deterministic opening for three alternative team trajectories.
            cut[j%2]=(greedy || rand25()<.27f)?0:10+rg()%175;
        }
        reset24(init+2*j);
        int t=0,i=j%2,q=partner[j],start=used;
        Memory m;m.initialize(all[0],i);
        while(t<400){
            float *f=obs+NX*used,*h=hints+NA*used,*y=roll+Y*used;
            int d=m.features(all[0],i,t,f,h);
            if(d>NX)return -d;
            fill(f+d,f+NX,0.f);
            int opt=fn->choose(f,h,rand25(),greedy||t<cut[i]);
            int begin=t;
            fill(y,y+Y,0.f);
            y[0]=opt;y[1]=t;y[2]=j;y[3]=cut[i];
            while(t<400){
                World z=all[0];
                int a=m.action(z,i,t,opt,t-begin);
                if(a<0){if(t>begin)break;else a=4;}
                B acts[2],raw[2][NF];
                acts[i]=a;
                int b=q>=0?peers[q].sample(z,t,temps[j],1-i,noise[i][t]):m.partner(z,1-i,t,-q);
                acts[i^1]=b;
                move24(acts,raw[0]);
                t++;
                m.note(z,all[0],i,a,t);
                for(int side=0;side<2;side++){
                    auto v=raw[i^side];
                    int id=5+4*side;
                    y[id]+=v[2];y[id+1]+=v[3];y[id+2]+=v[4];y[id+3]+=v[5];
                }
                y[13]+=raw[i][7];y[14]+=raw[i][8];y[15]+=raw[i][6];
                if(m.interrupt(z,all[0],i,a,t-begin,opt))break;
            }
            y[4]=t-begin;used++;
        }
        counts[j]=used-start;
    }
    return used;
}

PUBLIC int paired28(int seed,int batches,int greedy,const int* init,const int* partner,const float* temps,
        const Fn* fn,float*obs,float*hints,float*roll,int*counts){
    return play28<NIN,NA,16,Fn,forkmemory>(seed,batches,greedy,init,partner,temps,fn,obs,hints,roll,counts);
}
