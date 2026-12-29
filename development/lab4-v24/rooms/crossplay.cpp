#include "flow.h"
using namespace flow;
struct Sample{U key;uint32_t act,count;};
struct Bank{
    unordered_map<U,uint8_t> move;
    string prefix;int coding;
    inline int variant(U key) const{
        auto it=move.find(key);return it==move.end()?-1:int(it->second);
    }
    void load(string file){
        int p=file.find('@');
        coding=p==string::npos?0:atoi(file.substr(p+1).c_str());
        prefix=file.substr(0,p);move.reserve(500000);
        int loaded=0;
        for(auto suffix:{".data",".end"}){
            ifstream f(prefix+suffix,ios::binary);if(!f.good())continue;
            Sample s;
            while(f.read((char*)&s,sizeof s)){if(s.act<6)move[s.key]=s.act;loaded++;}
        }
        if(!loaded){
            ifstream f(prefix+".prior",ios::binary);
            Sample s;while(f.read((char*)&s,sizeof s)){if(s.act<6)move[s.key]=s.act;loaded++;}
        }
        assert(loaded);
    }
    inline int get(State z,int h)const{
        if(!coding||coding>=3){
            bool old=normalize; if(coding>=3)normalize=(coding==4); U code=encode(z); normalize=old;
            if(h<=110&&code<(U(1)<<56)){
                int a=variant(code|(U(h)<<56));if(a>=0)return a;
            }
            return variant(code);
        }
        auto s=z.s[0];int c=mate[s],g=z.h[1],a=z.h[0];
        bool keep=board[c]==2?
            (a==1&&item(z.items,c)!=1)||((a==3||g!=1)&&shelf(c))||(a==5&&min(z.p[0],z.p[1])>20):
            ((a==1&&(c==9||c==61))||(a==9&&c==17)||((a==3||a==5)&&(c==6||c==32)));
        if(!keep)z.s[0]=freeface[s];
        if(coding==1)z.s[1]=compressed[z.s[1]];
        U key=code(z);
        if(h<=99&&key<(U(1)<<57)){
            int a=variant(key|(U(h)<<57));if(a>=0)return a;
        }
        return variant(key);
    }
};
inline int choose(const State&z,const vector<Bank>&models,int h,int&miss){
    for(auto& b:models){
        int a=b.get(z,h);if(a>=0)return a;
        miss++;
    }
    int best=500,u=4,s=z.s[0],m=z.h[0];
    auto append=[&](int c,int bonus){
        int cost=reach[c][s]+bonus;
        if(cost<best)best=cost,u=firstStep[c][s];
    };
    if(m==1){
        if(min(z.p[0],z.p[1])<=20&&z.h[1]!=5)append(61,-14);
        append(9,1);
        for(uint32_t it=z.items;it;it>>=8){
            int c=it&63;if(it&128&&min(z.p[0],z.p[1])<=20)append(c,-12);
            if((it&192)==0&&max(z.p[0],z.p[1])>20)append(c,0);
        }
    }else if(m==9)append(17,0);
    else{
        for(int j=0;j<2;j++){
            int p=z.p[j];
            if(m==3&&p>20)append(pots[j],(p-21)*6);
            if(m==5&&p<=20)append(pots[j],p/3);
        }
        if(best==500)for(int c:counters)if(item(z.items,c)==1)append(c,0);
    }
    if(u<0||u>5)return 4;
    if(nxt[s][u]/4==z.s[1]/4)return gen()%5;
    return u;
}
int main(int argc,char**argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    assert(argc>=6);
    int fam=atoi(argv[2]),mask=atoi(argv[3]),n=atoi(argv[4]);
    init(argv[1],fam,-mask,0);
    vector<Bank>models(argc-5);
    for(int i=5;i<argc;i++)models[i-5].load(argv[i]);
    int sum=0,m=0,drops=0,zeros=0;
    for(int j=0;j<6;j++)if(mask&(1<<j)){
        int orders=0,miss=0,failed=0;
        vector<int> rates(models.size()+1);
        for(int e=0;e<n;e++){
            ownRole=e%2;gen.seed(13677+e*7919+j*331);
            auto [s,q]=starts[gen()%starts.size()];
            State z{0,{uint16_t(s),uint16_t(q)},{1,1},{23,23}};
            int count=0,frozen=0;U last=0;
            for(int t=0;t<400;t++){
                int errors=0;
                int a=choose(z,models,400-t,errors);rates[errors]++;
                U key=encode(z);frozen=last==key?frozen+1:0;last=key;
                if(frozen>4&&z.h[0]!=5)a=gen()%5;
                float p[6]={};probabilities(z,j,p,t);
                float rnd=randf();int b=0;
                while(b<5&&rnd>p[b])rnd-=p[b++];
                count+=flow::advance(z,a,b);
            }
            if(count==0)failed++;
            orders+=count;
        }
        cout<<" actor "<<fam<<" "<<j<<" n "<<n<<" mean "<<double(orders)/n<<" zero "<<failed<<" support ";
        for(auto c:rates)cout<<double(c)*100/(400*n)<<" ";cout<<endl;
        sum+=orders;m+=n;drops+=rates.back();zeros+=failed;
    }
    cout<<" policy "<<argv[5]<<" n "<<m<<" sales "<<sum<<" mean "<<double(sum)/m<<" zeros "<<zeros<<" missed% "<<double(drops)*100/(400*m)<<endl;
}
