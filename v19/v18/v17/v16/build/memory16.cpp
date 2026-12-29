// Clipped policy and value updates on a fresh set of complete episodes.
#include "evidence.h"
using namespace chrono;
constexpr int Width=64;
template<int X,int Y>
struct Matrix{
 float w[X][Y],b[Y];
 void setup(float gain){
    normal_distribution<float> d(0,gain*sqrtf(2.f/X));
    for(auto &r:w)for(float &x:r)x=d(gen);
 }
 inline void forward(const float* __restrict x,float* __restrict y,bool relu)const{
    memcpy(y,b,sizeof(b));
    for(int i=0;i<X;i++)if(x[i]!=0)for(int j=0;j<Y;j++)y[j]+=x[i]*w[i][j];
    if(relu)for(int j=0;j<Y;j++)y[j]=max(y[j],0.f);
 }
 inline void backward(const float* __restrict x,const float* __restrict dy,float* __restrict dx,Matrix& __restrict g)const{
    for(int j=0;j<Y;j++)g.b[j]+=dy[j];
    for(int i=0;i<X;i++){
        if(dx)dx[i]=0;
        if(x[i]==0)continue;
        float a=0;
        for(int j=0;j<Y;j++){g.w[i][j]+=x[i]*dy[j];if(dx)a+=dy[j]*w[i][j];}
        if(dx)dx[i]=a;
    }
 }
};
struct Net{
 Matrix<NX,Width>a;
 Matrix<Width,Width>b;
 Matrix<Width,8>c;
 void setup(){a.setup(.96f);b.setup(.92f);c.setup(.08f);}
};
#include "mixture14.h"
int group_id;
struct Population {
   Contender imit;
   int which;float jitter,tau;
   void start(int fixed){
       // Skill specialists span precise rules, noisy imitation and dense spatial policies.
       int v=gen()%100;
       which=group_id==0?0:group_id==1?(v<12?0:1):group_id==2?(v<27?1:2):group_id==3?1:(v<33?0:v<67?1:2);
       if(fixed>=0)which=group_id==0?0:group_id==1||group_id==3?1:group_id==2?2:fixed%3;
       imit.start(int(gen()%peers));
       if(which==2){which=2+int(gen()%countpg);}
       if(which==0){
           jitter=(style==0?.05f:style==1?.035f:.025f)*(.6f+.8f*randf());
       }else if(which==1){
           imit.temp*=.98f;imit.noise*=.85f;
       }else{tau=.65f+.7f*randf();jitter=randf()<.6f?0:.1f*randf();}
   }
   int act(const State&z,int t){
       if(which==1)return imit.act(z,t);
       if(randf()<jitter)return gen()%5;
       if(which>1)return pgset[which-2].sample(z,t,tau);
       int a=intent(z);
       if(a>=0)return a;
       return randf()<(a==-1?.15f:style==2?.10f:.25f)?gen()%5:4;
   }
};

struct Row:Input{int move;float prob,V,A,R;};
Net net,grad,first,second;
struct Trace{
 float h1[Width],h2[Width],out[8],soft[8];
 float compute(const Row&r){
    net.a.forward(r.x,h1,true);net.b.forward(h1,h2,true);net.c.forward(h2,out,false);
    float mx=-1e6f,sum=0;
    for(int i=0;i<6;i++)mx=max(mx,r.base[i]+out[i]);
    for(int i=0;i<6;i++){soft[i]=expf(max(-55.f,r.base[i]+out[i]-mx));sum+=soft[i];}
    for(int i=0;i<6;i++)soft[i]/=sum;
    return out[6];
 }
 int sample(bool arg){
    if(arg)return max_element(soft,soft+6)-soft;
    float u=randf();
    for(int j=0;j<6;j++){u-=soft[j];if(u<=0)return j;}
    return 4;
 }
 void backward(const Row&r,float entropy){
    float v=compute(r),w[8]={};
    float ratio=soft[r.move]/max(1e-8f,r.prob);
    float a=(r.A>=0?ratio>1.19f:ratio<.81f)?0:r.A*ratio;
    float H=0,logp[6];
    for(int j=0;j<6;j++){logp[j]=logf(soft[j]+1.e-7f);H+=logp[j]*soft[j];}
    for(int j=0;j<6;j++)w[j]=a*((j==r.move)-soft[j])+entropy*soft[j]*(H-logp[j]);
    w[6]=.85f*max(-1.f,min(1.f,r.R-v));
    float d1[Width],d2[Width];
    net.c.backward(h2,w,d2,grad.c);net.b.backward(h1,d2,d1,grad.b);net.a.backward(r.x,d1,nullptr,grad.a);
 }
};
int updates=0;
void apply(int n,float rate){
    int size=sizeof(Net)/sizeof(float);
    float *p=(float*)&net,*g=(float*)&grad,*m=(float*)&first,*v=(float*)&second;
    float norm=0;
    for(int i=0;i<size;i++)norm+=g[i]*g[i];
    float k=1/max(float(n),sqrtf(norm)*1.25f);
    updates++;
    float alpha=rate*sqrtf(1-powf(.999f,updates))/(1-powf(.9f,updates));
    for(int i=0;i<size;i++){
        float q=g[i]*k;
        m[i]=.9f*m[i]+.1f*q;v[i]=.999f*v[i]+.001f*q*q;
        p[i]+=alpha*m[i]/(sqrtf(v[i])+1e-6f);g[i]=0;
    }
}
float gammaR=.990f,lambda=.93f;
int episode(Row*rows,bool arg,int selected=-1){
    auto start=starts[gen()%starts.size()];ownRole=gen()%2;
    State z{0,{(uint16_t)start.first,(uint16_t)start.second},{1,1},{23,23}};
    Population other;other.start(selected);
    int meals=0;
    float phi=shapeValue(z);
    Memory history;
    for(int t=0;t<400;t++){
        Row&r=rows[t];
        r.build(z,history,t);
        Trace tr;
        r.V=tr.compute(r);
        int a=tr.sample(arg),b=other.act(z,t);
        r.move=a;r.prob=tr.soft[a];
        State old=z;
        int orders=dyn(z,a,b);
        meals+=orders;
        history.update(old,z,a);
        float now=t==399?0.f:shapeValue(z);
        float warm=0;
        if(old.items==z.items)for(int i=0;i<2;i++){
            int x=old.h[i],y=z.h[i];
            if(x==3&&y==1)warm+=.035f;
            if(x==5&&y==9)warm+=.065f;
        }
        if(history.clash>1)warm-=.012f;
        if(history.freeze>14&&history.stall>6&&z.h[0]!=5)warm-=.008f;
        r.R=orders+gammaR*now-phi+warm;phi=now;
    }
    float prev=0,adv=0;
    for(int t=399;t>=0;t--){
        Row&r=rows[t];r.A=adv=r.R+gammaR*(prev+lambda*adv)-r.V;r.R=r.V+r.A;prev=r.V;
    }
    return meals;
}
void saveModel(string fn){
    ofstream f(fn,ios::binary);
    f.write((char*)&net,sizeof(net));
}
int main(int argc,char**argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    string path=argv[1];int cycles=atoi(argv[2]);
    gen.seed(atoi(argv[3]));
    int batch=atoi(argv[4]),passes=atoi(argv[5]),checkpoint=atoi(argv[6]);
    int n=batch*400;
    int layouts;cin>>layouts;vector<streampos>pos;
    for(int i=0;i<layouts;i++){clearBoard();pos.push_back(cin.tellg());prepare();}
    cin>>peers;assert(peers>=1&&peers<=8);
    for(int i=0;i<peers;i++)bank[i].load(cin);
    assert(cin.good());
    net.setup();
    group_id=atoi(argv[7]);
    if(group_id==2||group_id==4)readpg(path+".bin");
    if(argc>8){
        ifstream w(argv[8],ios::binary);
        w.read((char*)&net,sizeof(float)*192*64);
        memset(net.a.w[192],0,sizeof(float)*64*64);
        w.read((char*)net.a.b,sizeof(net)-sizeof(float)*256*64);
        assert(w.good());
    }
    vector<Row> data(n);vector<int>perm(n);
    iota(perm.begin(),perm.end(),0);
    auto tic=steady_clock::now();
    double total=0;int count=0;
    for(int it=0;it<=cycles;it++){
        if(layouts>1){clearBoard();cin.clear();cin.seekg(pos[gen()%layouts]);prepare();}
        if(it%checkpoint==0||it==cycles){
            auto rng=gen;int score=0;
            for(int j=0;j<48;j++)score+=episode(data.data(),true,j%(peers+1));
            gen=rng;
            cout<<it<<" "<<it*n<<" "<<total/max(count,1)<<" "<<score/48.f<<" "<<duration<double>(steady_clock::now()-tic).count()<<endl;
            total=count=0;
            saveModel(path+"-"+to_string(it)+".raw");
        }
        if(it==cycles)break;
        for(int e=0;e<batch;e++){total+=episode(&data[e*400],false);count++;}
        float mean=0,sq=0;
        for(auto&r:data){mean+=r.A;sq+=r.A*r.A;}
        mean/=n;float scale=1.f/sqrtf(max(sq/n-mean*mean,.0001f));
        for(auto&r:data)r.A=(r.A-mean)*scale;
        float prog=float(it)/cycles,rate=(argc>8?.00041f:.00105f)*(1-.85f*prog),ent=.020f*(1-.85f*prog);
        for(int i=0;i<passes;i++){
            shuffle(perm.begin(),perm.end(),gen);
            for(int j=0;j<n;j+=320){
                int b=min(320,n-j);
                for(int k=j;k<j+b;k++){Trace t;t.backward(data[perm[k]],ent);}
                apply(b,rate);
            }
        }
    }
}

