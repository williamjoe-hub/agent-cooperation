// Offline average softmax response. Weights come solely from independent training peers.
namespace responses28 {
constexpr int Z=96;
struct Net {
    float A[MAXC*26][Z],a[Z],B[Z][Z],b[Z],C[Z][6],c[6];
    void readFrom(ifstream& f) {
        f.read((char*)A,W*H*26*sizeof(A[0]));
        f.read((char*)a,sizeof a);
        f.read((char*)B,sizeof B);
        f.read((char*)b,sizeof b);
        f.read((char*)C,sizeof C);
        f.read((char*)c,sizeof c);
        if(!f)abort();
    }
    void logits(const State& z,float temp,float weight,float* sum) const {
        alignas(16) float x[Z],y[Z],r[6];
        memcpy(x,a,sizeof x);memcpy(y,b,sizeof y);memcpy(r,c,sizeof r);
        auto add=[&](int cell,int idx,float v=1.f){
            if(v)for(int k=0;k<Z;k++)x[k]+=v*A[26*cell+idx][k];
        };
        for(int i=0;i<2;i++){
            int s=z.s[i^1],h=z.h[i^1];
            add(s/4,i);add(s/4,2+4*i+s%4);
            if(h==3)add(s/4,23);else if(h==5)add(s/4,22);else if(h==9){add(s/4,18,3);add(s/4,21);}
        }
        for(int i=0;i<np;i++){
            int loc=pots[i],p=z.p[i];
            if(p>=20)add(loc,16,23-p);
            else{add(loc,18,3);add(loc,20,p);if(!p)add(loc,21);}
        }
        for(auto it=z.items;it;it>>=8){
            int j=it&255,f=j%82;
            add(f,11,-1);
            if(j>=164){add(f,18,3);add(f,21);}
            else add(f,j>=82?22:23);
        }
        for(int i=0;i<Z;i++){
            float v=tanhf(x[i]);
            for(int k=0;k<Z;k++)y[k]+=v*B[i][k];
        }
        for(int i=0;i<Z;i++){
            float v=tanhf(y[i]);
            for(int k=0;k<6;k++)r[k]+=v*C[i][k];
        }
        float m=*max_element(r,r+6),tot=0;
        for(float&v:r){v=expf((v-m)/temp);tot+=v;}
        for(int i=0;i<6;i++)sum[i]+=r[i]*(weight/tot);
    }
};
vector<Net> population;
float tau,mix;
void prepare(string file){
    ifstream f(file+".peers",ios::binary);
    int n=0;
    f.read((char*)&n,4);f.read((char*)&tau,4);f.read((char*)&mix,4);
    if(!f||n<1||n>48)abort();
    population.resize(n);
    for(auto& v:population)v.readFrom(f);
    if(f.peek()!=EOF)abort();
}
}
void forecast(const State &z,float*p){
    using namespace responses28;
    if(mix>0){rules28(z,p);for(int k=0;k<6;k++)p[k]*=mix;}
    else fill(p,p+6,0.f);
    for(auto &v:population)v.logits(z,tau,(1.f-mix)/population.size(),p);
    float sum=0.f;
    for(int k=0;k<6;k++){if(p[k]<.0004f)p[k]=0;sum+=p[k];}
    for(int k=0;k<6;k++)p[k]/=sum;
}

