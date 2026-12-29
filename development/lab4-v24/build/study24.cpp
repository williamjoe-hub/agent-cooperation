// Estimate how completely an offline response policy covers alternative teachers.
// This is a training diagnostic; the final comparison is always performed in Python.
#include "lib/counter24.h"
#include "lib/dpnn24.h"
#include <cassert>
#include <sstream>
#include <iomanip>
#include <limits>
#include <algorithm>
#include <cmath>
using namespace std;

struct Choice{ U key; uint32_t action,vis; };
int coarse[MAXS],full[MAXS];
struct Table {
    vector<uint32_t> index;
    vector<Choice> rows;
    uint32_t mask;
    int coding;
    void load(string path,int form){
        coding=form;
        ifstream f(path,ios::binary|ios::ate);assert(f.good());
        auto size=f.tellg();f.seekg(0);
        rows.resize(size/sizeof(Choice));f.read((char*)rows.data(),size);
        assert(f.good());
        size_t cnt=1;while(cnt<rows.size()*1.7)cnt*=2;
        index.resize(cnt,0);mask=cnt-1;
        for(int j=0;j<int(rows.size());j++){
            uint32_t i=hash64(rows[j].key)&mask;
            while(index[i])i=(i+1)&mask;
            index[i]=j+1;
        }
    }
    int find(U key)const{
        uint32_t i=hash64(key)&mask;
        while(index[i]){
            auto &r=rows[index[i]-1]; if(r.key==key)return int(r.action);
            i=(i+1)&mask;
        }
        return -1;
    }
    int action(State z,int h)const{
        if(z.items>=0x1000000)return -1;
        if(coding!=10){
            uint32_t orig=z.items,x=0;
            for(int j=0;orig;j++,orig>>=8){
                int c=orig&255;
                if(c>=164)return -1;
                x|=uint32_t(c>=82?c+46:c)<<(8*j);
            }
            z.items=x;
        }
        z.s[0]=coarse[z.s[0]];
        if(coding==4)z.s[1]=coarse[z.s[1]];
        auto key=code(z);
        if(h<64){
            int a=find(key|(U(h)<<58));if(a>=0)return a;
        }
        return find(key);
    }
};
static inline int retreat24(State z,int count){
    int s=z.s[0],q=z.s[1];
    swap(z.s[0],z.s[1]);swap(z.h[0],z.h[1]);style=0;
    int a=intent(z);
    if(count<=2&&a>=0)return a;
    if(a>=0&&randf()<.25f)return a;
    int moves[4],n=0;
    for(int v=0;v<4;v++)if(nxt[s][v]/4!=q/4&&nxt[s][v]/4!=s/4)moves[n++]=v;
    return n?moves[gen()%n]:4;
}
int main(int argc,char **argv){
    ios::sync_with_stdio(false);
    int n=atoi(argv[1]),seed0=atoi(argv[2]);string path=argv[3];
    int count;cin>>count;assert(count==1);clearBoard();prepare();
    assert(starts.size()==320);
    for(int c:floor_){
        int r=-1;
        for(int s=4*c;s<4*c+4;s++){
            if(board[mate[s]]==1){if(r<0)r=s;coarse[s]=r;}
            else coarse[s]=s;
        }
    }
    readpg(path);
    for(int book=4;book+1<argc;book+=2){
        Table a;a.load(argv[book],atoi(argv[book+1]));
        for(int j=0;j<countpg;j++){
            int stat[22]={};gen.seed(seed0+487*j);
            for(int ep=0;ep<n;ep++){
                ownRole=ep&1;
                auto pair=starts[gen()%starts.size()];
                State z{0,{(uint16_t)pair.first,(uint16_t)pair.second},{1,1},{23,23}};
                int orders=0,still=0,empty=0,wander=0,last=4,dry=0;
                for(int t=0;t<400;t++){
                    int u=a.action(z,400-t);
                    int b=pgset[j].sample(z,t,1.f);
                    if(u<0){stat[2]++;u=retreat24(z,still);}
                    if(still>=5||dry>=31||(still>=3&&u==last)){
                        stat[3]++;u=retreat24(z,10);
                        if(dry>33)dry=9;
                    }
                    auto root=z;int earned=dyn(z,u,b);
                    int g=root.h[1],h=z.h[1],p=root.s[1];
                    if(g!=h){
                        stat[4]++;int c=mate[p];
                        if(g==3&&board[c]==8)stat[5]++;
                        if(g==5&&h==9)stat[6]++;
                        if(g==9&&board[c]==7)stat[7]++;
                        if(g==9&&board[c]==2)stat[8]++;
                        if(g==1&&h==3)stat[9]++;
                        if(g==1&&h==5)stat[10]++;
                        empty=0;
                    }else empty++;
                    if(empty>=20)stat[11]++;
                    if(z.s[1]/4==p/4)stat[12]++;
                    if(z.s[0]/4!=nxt[root.s[0]][u]/4)stat[13]++;
                    if(z.p[0]==0||z.p[1]==0)stat[14]++;
                    if(z.items)stat[15]++;
                    if(root.h[0]==3&&z.h[0]==1&&board[mate[root.s[0]]]==8)stat[16]++;
                    if(root.h[0]==5&&z.h[0]==9)stat[17]++;
                    if(!t||code(z)!=code(root))still=0;else still++;
                    if(root.h[0]==z.h[0]&&root.h[1]==z.h[1]&&z.p[0]==root.p[0]&&z.p[1]==root.p[1])dry++;else dry=0;
                    last=u;
                    if(!orders&&!earned)stat[18]++;
                    if(t<50&&g==3&&g!=h&&board[mate[p]]==8)stat[19]++;
                    if(t<50&&h==9&&g!=h)stat[20]++;
                    if(t<50&&g!=h)stat[21]++;
                    orders+=earned;
                }
                stat[0]+=orders;stat[1]+=!orders;
            }
            cout<<(book-4)/2<<" "<<j;
            for(int v:stat)cout<<" "<<v;
            cout<<endl;
        }
    }
}
