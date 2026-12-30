// Distributional partner model. Fixed proxy policies, never the current counterpart.
// A likelihood correction uses visible poses and hand transitions within this round.
struct Belief30 {
    static constexpr int K=10;
    float slow[K]={},fast[K]={},err[K]={};
    float count=0,window=0;
    void infer(const World&z,int i,int t,float pr[K][6])const{
        int key[32],mass[32],used=0;
        auto push=[&](int cell,int f,int v=1){if(v&&used<32){key[used]=26*cell+f;mass[used++]=v;}};
        for(int r=0;r<2;r++){
            int v=i^1^r,s=z.pose[v],c=s/4,h=z.hand[v];
            push(c,r);push(c,2+4*r+s%4);
            if(h==3)push(c,23);
            if(h==5)push(c,22);
            if(h==9){push(c,18,3);push(c,21);}
        }
        for(int l=0;l<n_pots;l++){
            int c=design[l],p=z.stage[l];
            if(p>=20)push(c,16,23-p);
            else{push(c,18,3);push(c,20,p);if(!p)push(c,21);}
        }
        for(int f=0;f<length;f++)if(z.stock[f]){
            push(f,11,-1);
            if(z.stock[f]==9){push(f,18,3);push(f,21);}
            else push(f,z.stock[f]==5?22:23);
        }
        if(t>360)push(0,25);
        for(int l=0;l<K;l++){
            auto& net=peers[peers.size()-K+l];
            float x[Z],y[Z];auto p=pr[l];
            memcpy(x,net.a,sizeof x);memcpy(y,net.b,sizeof y);memcpy(p,net.c,sizeof net.c);
            for(int f=0;f<used;f++)for(int a=0;a<Z;a++)x[a]+=mass[f]*net.A[key[f]][a];
            for(int a=0;a<Z;a++){
                float v=tanhf(x[a]);
                for(int b=0;b<Z;b++)y[b]+=v*net.B[a][b];
            }
            for(int a=0;a<Z;a++){
                float v=tanhf(y[a]);
                for(int b=0;b<6;b++)p[b]+=v*net.C[a][b];
            }
            float mx=*max_element(p,p+6),s=0;
            for(int b=0;b<6;b++){p[b]=expf((p[b]-mx)*.93f);s+=p[b];}
            for(int b=0;b<6;b++)p[b]/=s;
        }
    }
    void learn(const World&x,const World&z,int i,int t){
        int j=i^1,a=x.pose[j],b=z.pose[j];
        bool change=x.hand[j]!=z.hand[j];
        if(t%5!=1&&!change)return;
        float pr[K][6];infer(x,i,t-1,pr);
        int m=change?5:a!=b?b%4:-1;
        count+=1;window=window*.906f+1;
        for(int l=0;l<K;l++){
            auto p=pr[l];
            float u=m<0?p[4]+p[5]+((adj[a][a%4]==a||adj[a][a%4]/4==x.pose[i]/4)?p[a%4]:0.f):p[m];
            float cost=logf(.012f+.955f*u);
            slow[l]+=cost;fast[l]=fast[l]*.906f+cost;
            err[l]+=u<.08f;
        }
    }
    int extend(const World&z,int i,int t,float*x,int n)const{
        float pr[K][6];infer(z,i,t,pr);
        float scale=min(.72f,5.2f/(count+2.f)+.094f);
        float best=*max_element(slow,slow+K);
        float likely[K],sum=.0f;
        for(int l=0;l<K;l++){likely[l]=expf(scale*(slow[l]-best));sum+=likely[l];}
        float mean[6]={},flat[6]={},peak[6]={},sumsq[6]={};
        for(int l=0;l<K;l++){
            float w=likely[l]/sum;
            x[n++]=w*2.1f-.21f;
            x[n++]=max(-2.f,3.f*(slow[l]-best)/(count+5));
            x[n++]=(slow[l]+1.4f*count)/(count+4);
            x[n++]=(fast[l]+1.4f*window)/(window+2);
            x[n++]=err[l]*2.f/(count+3);
            for(int a=0;a<6;a++){
                float v=pr[l][a];mean[a]+=w*v;flat[a]+=.1f*v;
                peak[a]=max(peak[a],v);sumsq[a]+=w*v*v;
                x[n++]=(v-.16666667f)*.85f;
            }
        }
        for(int a=0;a<6;a++){
            x[n++]=(mean[a]-.16666667f)*2.2f;
            x[n++]=(mean[a]-flat[a])*2.f;
            x[n++]=(sumsq[a]-mean[a]*mean[a])*4.f;
        }
        return n;
    }
};

