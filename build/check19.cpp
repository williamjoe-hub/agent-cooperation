#include "trunk19.h"

int main(int argc,char**argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    int layouts;cin>>layouts;
    for(int i=0;i<layouts;i++){clearBoard();prepare();}
    cin>>peers;for(int i=0;i<peers;i++)bank[i].load(cin);
    ifstream w(argv[1],ios::binary);w.read((char*)&net.a,sizeof(net.a));w.read((char*)&net.b,sizeof(net.b));
    for(auto &row:net.c.w)w.read((char*)row,24*sizeof(float));
    w.read((char*)net.c.b,24*sizeof(float));assert(w.good());
    gen.seed(109265);cout.precision(9);
    for(int k=0;k<4;k++){
        auto st=starts[gen()%starts.size()];
        ownRole=k%2;
        State z{0,{(uint16_t)st.first,(uint16_t)st.second},{1,1},{23,23}};
        Contender other;other.start(k%peers);
        Memory r;
        for(int t=0;t<400;t++){
            Trace tr;Row row;row.build(z,r,t);tr.compute(row);
            int job=tr.sample(true),a=action18(z,job,row.cell[job]),b=other.act(z,t);r.job=job;
            State old=z;int inc=dyn(z,a,b);
            cout<<k<<" "<<t<<" "<<old.s[0]<<" "<<old.s[1]<<" "<<a<<" "<<b<<" "<<inc<<" "<<z.s[0]<<" "<<z.s[1]<<" "<<int(z.h[0])<<" "<<int(z.h[1])<<" "<<int(z.p[0])<<" "<<int(z.p[1]);
            for(int x=0;x<15;x++)cout<<" "<<tr.out[x]+row.base[x];
            for(int x=0;x<NX;x++)cout<<" "<<row.x[x];cout<<"\n";
            r.update(old,z,a);
        }
    }
}

