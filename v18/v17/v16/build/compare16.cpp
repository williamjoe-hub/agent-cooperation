#include "core16.h"
int main(int argc,char**argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    int layouts;cin>>layouts;
    for(int i=0;i<layouts;i++){clearBoard();prepare();}
    cin>>peers;for(int i=0;i<peers;i++)bank[i].load(cin);
    ifstream w(argv[1],ios::binary);w.read((char*)&net,sizeof(net));assert(w.good());
    gen.seed(514881);cout.precision(9);
    for(int k=0;k<4;k++){
        auto st=starts[gen()%starts.size()];ownRole=k%2;
        State z{0,{(uint16_t)st.first,(uint16_t)st.second},{1,1},{23,23}};
        Contender other;other.start(k%peers);
        Memory r;
        for(int t=0;t<400;){
            Trace tr;Row row;row.build(z,r,t);tr.compute(row);
            int u=tr.sample(true),f=row.target[u],dt=0;
            while(t<400){
                int a=primitive(z,u,f),b=other.act(z,t);
                State old=z;int inc=dyn(z,a,b);
                cout<<k<<" "<<t<<" "<<old.s[0]<<" "<<old.s[1]<<" "<<a<<" "<<b<<" "<<inc<<" "<<z.s[0]<<" "<<z.s[1]<<" "<<int(z.h[0])<<" "<<int(z.h[1])<<" "<<int(z.p[0])<<" "<<int(z.p[1])<<" "<<dt<<" "<<u<<" "<<f;
                if(!dt){
                    for(int x=0;x<9;x++)cout<<" "<<tr.out[x]+row.base[x];
                    for(int x=0;x<NX;x++)cout<<" "<<row.x[x];
                }
                cout<<"\n";
                r.update(old,z,a);dt++;t++;
                if(stop(old,z,a,u,dt))break;
                if(f>=0&&nxt[z.s[0]][firstStep[f][z.s[0]]]/4==z.s[1]/4)break;
            }
        }
    }
}
