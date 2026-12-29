// Local behavior-cloned and policy-gradient teammates with the course features.
struct DensePeer{
    float A[26*81][80],a[80],B[80][80],b[80],C[80][6],c[6];
    void load(istream&f){
        f.read((char*)A,26*W*H*80*4);
        f.read((char*)a,sizeof a);
        f.read((char*)B,sizeof B);
        f.read((char*)b,sizeof b);
        f.read((char*)C,sizeof C);
        f.read((char*)c,sizeof c);
    }
    int sample(const State&z,int t,float temp,float *probs=nullptr){
        float x[80],y[80],p[6];memcpy(x,a,sizeof x);memcpy(y,b,sizeof y);memcpy(p,c,sizeof p);
        auto add=[&](int f,int j,float scale=1.f){if(scale)for(int u=0;u<80;u++)x[u]+=scale*A[f*26+j][u];};
        for(int i=0;i<2;i++){
            int s=z.s[1-i],h=z.h[1-i];
            add(s/4,i);add(s/4,2+4*i+s%4);
            if(h==3)add(s/4,23);
            if(h==5)add(s/4,22);
            if(h==9){add(s/4,18,3);add(s/4,21);}
        }
        for(int i=0;i<np;i++){
            int f=pots[i],u=z.p[i];
            add(f,10);if(u>=20)add(f,16,23-u);
            else{add(f,18,3);add(f,20,u);if(!u)add(f,21);}
        }
        for(int f:onions)add(f,12);
        for(int f:plates)add(f,14);
        for(int f:goals)add(f,15);
        for(int f=0;f<W*H;f++)if(board[f]==2){
            int v=get(z.items,f);if(v==9){add(f,18,3);add(f,21);}else add(f,v==1?11:v==5?22:23);
        }
        if(t>360)for(int f=0;f<W*H;f++)add(f,25);
        for(int i=0;i<80;i++){
            float s=tanhf(x[i]);for(int j=0;j<80;j++)y[j]+=s*B[i][j];
        }
        for(int i=0;i<80;i++){
            float s=tanhf(y[i]);for(int j=0;j<6;j++)p[j]+=s*C[i][j];
        }
        float m=*max_element(p,p+6),s=0;
        for(float&v:p)s+=expf((v-m)/temp),v=s;
        if(probs){
           for(int j=0;j<6;j++)probs[j]+=(p[j]-(j?p[j-1]:0))/s;
           return -1;
        }
        float u=randf()*s;
        for(int i=0;i<6;i++)if(u<p[i])return i;
        return 4;
    }
};
DensePeer pgset[64];
int countpg;
void readpg(string name){
    ifstream f(name,ios::binary);f.read((char*)&countpg,4);
    assert(f.good()&&countpg>=1&&countpg<=64);
    for(int i=0;i<countpg;i++)pgset[i].load(f);
    assert(f.good());
}
struct Mix{
    Contender natural;
    float temp,eps;
    int n;
    void start(int selected){
        n=selected<0?(gen()%10<7?int(gen()%countpg):-1):(selected<countpg?selected:-1);
        temp=.65f+.75f*randf();
        eps=randf()<.6f?0.f:.085f*randf();
        natural.start(int(gen()%peers));
    }
    int act(const State&z,int t){
        if(n<0)return natural.act(z,t);
        return randf()<eps?gen()%5:pgset[n].sample(z,t,temp);
    }
};
