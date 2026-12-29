// Counterfactual PPO teacher with an optional time-dependent response table.
namespace opts28 {
using Key=uint64_t;
struct Lookup{Key key;int count,move;};
static vector<Lookup> cache; static int mask,can[4*MAXF];
static inline int bucket(Key v){
    Key w=(v^(v>>30))*0xbf58476d1ce4e5b9ULL;w=(w^(w>>27))*0x94d049bb133111ebULL;
    int h=(w^(w>>31))&mask;
    while(cache[h].count&&cache[h].key!=v)h=(h+1)&mask;
    return h;
}
PUBLIC int table28(int entries,const Key* keys,const int* moves,const int* counts) {
    int k=1;while(k<entries*2)k*=2;
    mask=k-1;
    cache.assign(k,Lookup{});
    for(int j=0;j<entries;j++)cache[bucket(keys[j])]=Lookup{keys[j],counts[j],moves[j]};
    for(int c=0;c<length;c++)if(board[c]==1){
        int prev=-1;
        for(int a=0;a<4;a++){
            int s=4*c+a;
            if(board[c+offset[a]]==1){
                if(prev<0)prev=s;
                can[s]=prev;
            }else can[s]=s;
        }
    }
    return entries;
}
int option(const World& z,int i,int t,int cutoff,int flags){
    if(!mask)return -1;
    Key d=0;
    for(int c=length-1;c>=0;c--)if(z.stock[c]){
        d=(d<<8)+c+(z.stock[c]==9?164:z.stock[c]==5?82:0);
        if(d>=16777216)return -1;
    }
    Key v=(d<<34)|(Key(can[z.pose[i]])<<25)|(z.pose[1-i]<<16)|((z.hand[i]>>1)<<13)|((z.hand[1-i]>>1)<<10)|(z.stage[0]<<5)|z.stage[1];
    if(v<(Key(1)<<50)&&!(flags&32)){
        auto &x=cache[bucket(v|(Key(416-t)<<54))];
        if(x.count>=cutoff)return x.move;
    }
    auto &x=cache[bucket(v)];
    return x.count>=cutoff?x.move:-1;
}
}
