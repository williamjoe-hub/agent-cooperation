// Clipped policy and value updates on a fresh set of complete episodes.
#include "pass19.h"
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
 Matrix<Width,24>c;
 void setup(){a.setup(.96f);b.setup(.92f);c.setup(.08f);}
};
#include "many18.h"
int group_id;
struct Population {
   Contender imit;
   int which;float jitter,tau;
   void start(int fixed){
       // Skill specialists span precise rules, noisy imitation and dense spatial policies.
       int v=gen()%100;
       which=group_id==0?0:group_id==1?(v<12?0:1):group_id==2?(v<0?1:2):group_id==3?1:(v<33?0:v<67?1:2);
       if(fixed>=0)which=group_id==0?0:group_id==1||group_id==3?1:group_id==2?2:fixed%3;
       imit.start(int(gen()%peers));
       if(which==2){which=2+int(gen()%countpg);}
       if(which==0){
           jitter=(style==0?.05f:style==1?.035f:.025f)*(.6f+.8f*randf());
       }else if(which==1){
           imit.temp*=.98f;imit.noise*=.85f;
       }else{tau=.80f+.4f*randf();jitter=0;}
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

struct Row:Input{int move,alt,partner,transfer,blocked;float prob,V,A,R,extra;};
Net net,grad,first,second;
struct Trace{
 float h1[Width],h2[Width],out[24],soft[16];
 float compute(const Row&r){
    net.a.forward(r.x,h1,true);net.b.forward(h1,h2,true);net.c.forward(h2,out,false);
    float mx=-1e6f,sum=0;
    for(int i=0;i<15;i++)mx=max(mx,r.base[i]+out[i]);
    for(int i=0;i<15;i++){soft[i]=expf(max(-55.f,r.base[i]+out[i]-mx));sum+=soft[i];}
    for(int i=0;i<15;i++)soft[i]/=sum;
    return out[16];
 }
 int sample(bool arg){
    if(arg)return max_element(soft,soft+15)-soft;
    float u=randf();
    for(int j=0;j<15;j++){u-=soft[j];if(u<=0)return j;}
    return 10;
 }
 void backward(const Row&r,float entropy){
    float v=compute(r),w[24]={};
    float ratio=soft[r.move]/max(1e-8f,r.prob);
    float a=(r.A>=0?ratio>1.19f:ratio<.81f)?0:r.A*ratio;
    float H=0,logp[16];
    for(int j=0;j<15;j++){logp[j]=logf(soft[j]+1.e-7f);H+=logp[j]*soft[j];}
    for(int j=0;j<15;j++)w[j]=a*((j==r.move)-soft[j])+entropy*soft[j]*(H-logp[j]);
    w[16]=.85f*max(-1.f,min(1.f,r.R-v));
    for(int k=0;k<3;k++){
        float label=k==0?r.transfer:k==1?r.blocked:r.partner;
        w[17+k]=.095f*(label-1.f/(1.f+expf(-out[17+k])));
    }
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
// A clipped, duration-discounted policy gradient on workstation choices.
long long jobs=0,arrivals=0;
int used=0;
int episode(Row *rows,bool arg,int selected=-1){
    auto start=starts[gen()%starts.size()];ownRole=gen()%2;
    State z{0,{(uint16_t)start.first,(uint16_t)start.second},{1,1},{23,23}};
    Population other;other.start(selected);
    Memory h; int count=0,t=0,n=0;
    while(t<400){
        Row&r=rows[n++];r.build(z,h,t);
        Trace tr;r.V=tr.compute(r);
        int j=tr.sample(arg),f=r.cell[j];r.move=j;r.prob=tr.soft[j];
        r.R=0;r.extra=1;r.alt=0;r.transfer=0;r.blocked=0;r.partner=0;
        h.job=j;
        float startV=value18(z);
        for(int m=0;m<11&&t<400;m++){
            State old=z;
            int a=action18(z,j,f),b=other.act(z,t);
            int d=dyn(z,a,b);
            h.update(old,z,a);
            bool clash=nxt[old.s[0]][a]!=z.s[0];
            bool own=z.h[0]!=old.h[0];
            bool mate=z.h[1]!=old.h[1];
            r.blocked|=clash;r.transfer|=own;
            r.partner|=mate&&old.h[1]!=1&&old.items==z.items;
            r.R+=r.extra*(d-.011f*clash-.008f*(h.stall>=5&&z.h[0]!=5)-.006f*(h.freeze>=17&&h.rest>=10)-.0015f*(h.overdue>=18));
            r.extra*=.997f;r.alt++;count+=d;t++;
            if(j>=10||clash||own||m>=5||!valid18(z,j,f)||h.stall>4)break;
            if(mate&&m>=2)break;
        }
        if(!arg){jobs++;arrivals+=r.transfer;}
        r.R+=(t<400?r.extra*value18(z):0.f)-startV;
    }
    float prev=0,adv=0;
    for(int j=n-1;j>=0;j--){
        Row&r=rows[j];
        r.A=adv=r.R+r.extra*(prev+.935f*adv)-r.V;r.R=r.V+r.A;prev=r.V;
    }
    used=n;
    return count;
}
void saveModel(string fn){
    ofstream f(fn,ios::binary);
    f.write((char*)&net.a,sizeof(net.a));
    f.write((char*)&net.b,sizeof(net.b));
    for(auto &row:net.c.w)f.write((char*)row,24*sizeof(float));
    f.write((char*)net.c.b,24*sizeof(float));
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
        w.read((char*)net.a.w,208*Width*4);memset(net.a.w+208,0,(NX-208)*Width*4);w.read((char*)net.a.b,sizeof(net.a.b));w.read((char*)&net.b,sizeof(net.b));
        for(auto &row:net.c.w)w.read((char*)row,24*sizeof(float));
        w.read((char*)net.c.b,24*sizeof(float));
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
            cout<<it<<" "<<it*batch*400<<" "<<total/max(count,1)<<" "<<score/48.f<<" "<<duration<double>(steady_clock::now()-tic).count()<<" "<<jobs<<" "<<arrivals<<endl;
            total=count=0;
            saveModel(path+"-"+to_string(it)+".raw");
        }
        if(it==cycles)break;
        n=0;for(int e=0;e<batch;e++){total+=episode(&data[n],false);n+=used;count++;}
        iota(perm.begin(),perm.begin()+n,0);
        float mean=0,sq=0;
        for(int i=0;i<n;i++){Row&r=data[i];mean+=r.A;sq+=r.A*r.A;}
        mean/=n;float scale=1.f/sqrtf(max(sq/n-mean*mean,.0001f));
        for(int i=0;i<n;i++)data[i].A=(data[i].A-mean)*scale;
        float prog=float(it)/cycles,rate=(argc>8?.00069f:.00125f)*(1-.85f*prog),ent=.031f*(1-.85f*prog);
        for(int i=0;i<passes;i++){
            shuffle(perm.begin(),perm.begin()+n,gen);
            for(int j=0;j<n;j+=320){
                int b=min(320,n-j);
                for(int k=j;k<j+b;k++){Trace t;t.backward(data[perm[k]],ent);}
                apply(b,rate);
            }
        }
    }
}


