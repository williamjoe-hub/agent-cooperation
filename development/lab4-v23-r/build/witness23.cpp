// Build a likelihood cache over states visited by the local training cohorts.

#include "seed22.h"
#undef main
int main(int argc,char**argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    int count;cin>>count;clearBoard();prepare();
    cin>>peers;for(int j=0;j<peers;j++)bank[j].load(cin);
    string dir=argv[1];readpg(dir+".pg");
    ifstream m(dir+".nn",ios::binary);m.read((char*)actors,sizeof actors);assert(m.good());
    ifstream k(dir+".states",ios::binary);ofstream f(dir+".prob",ios::binary);
    U key;
    while(k.read((char*)&key,8)){
        State z=unpack21(key);float v[3][6]={};
        for(int i=0;i<peers;i++){
            ownRole=i%2;
            bank[i].sample(z,100,bank[i].tmp,0,v[0]);
        }
        for(int j=0;j<6;j++)v[0][j]=v[0][j]*.95f/peers+(j<5?.01f:0);
        for(int i=0;i<6;i++)actors[i].sample(z,i%2,v[1]);
        for(int j=0;j<6;j++)v[1][j]/=6;
        for(int j=0;j<countpg;j++)pgset[j].sample(z,100,.98f,v[2]);
        for(int j=0;j<6;j++)v[2][j]/=countpg;
        f.write((char*)v,sizeof v);
    }
}

