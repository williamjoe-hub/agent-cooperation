// Procedural team model. Reachability follows public greedy teammate's BFS ordering.
struct Intent26 { int distance=90,act=4,rotate=0,c=0; };
static Intent26 intent26[512][128][4];
static bool made26[512];
inline void reach26(int pose){
    if(made26[pose])return;
    made26[pose]=true;
    int pos=pose/4;
    int dist[128]={},todo[128],first[128],nxt=1;
    todo[0]=pos;dist[pos]=1;
    for(int j=0;j<nxt;j++){
        int c=todo[j];
        for(int a=0;a<4;a++){
            int d=c+offset[a];
            if(board[d]==1){
                if(!dist[d]){
                    dist[d]=1+dist[c];todo[nxt++]=d;
                    first[d]=j?first[c]:a;
                }
            }else{
                int turn=pose%4!=a;
                intent26[pose][d][a]={dist[c]-1,j?first[c]:turn?a:5,turn,d};
            }
        }
    }
}
inline int greedy26(const World&z,int j,int style,int*goal=nullptr){
    int s=z.pose[j],q=z.pose[1-j],h=z.hand[j],g=z.hand[1-j];
    reach26(s);
    float top=1e5;
    int u=4,candidate=0;
    auto add=[&](int c,float penalty){
        for(int a=0;a<4;a++){
            auto opt=intent26[s][c][a];
            if(opt.distance>=90)continue;
            float gain=penalty+opt.distance+opt.rotate*.1f;
            if(gain<top-.001f){u=opt.act;candidate=c;top=gain;}
        }
    };
    bool need=max(z.stage[0],z.stage[1])>20,cook=min(z.stage[0],z.stage[1])<=20;
    if(h==9)add(17,0);
    else if(h==3&&need){
        for(int v=0;v<2;v++)if(z.stage[v]>20)add(design[v],0);
    }else if(h==5&&cook){
        for(int v=0;v<2;v++)if(z.stage[v]<=20)add(design[v],(style==2?.1f:.2f)*z.stage[v]);
    }else if(h==1){
        for(int c=0;c<length;c++){
            int l=z.stock[c]?int(z.stock[c]):board[c];
            if(l==9)add(c,style==1?-20:-12);
            else if(cook&&g!=5&&(l==5||l==6))add(c,(style==1?-8:-4)+(l==6));
            else if(need&&(l==3||l==4))add(c,l==3?0:1);
        }
    }else{
        for(int c=0;c<length;c++)if(board[c]==2&&!z.stock[c])add(c,12);
    }
    if(goal)*goal=candidate;
    if(top>1.e4f)return -2;
    if(adj[s][u]/4==q/4)return -1;
    return u;
}
inline int partner26(const World&z,int j,int k){
    int style=(k-1)%3;
    float noise=style==0?.05f:style==1?.035f:.025f;
    if(k>=7)noise*=1.55f;
    if(rand25()<noise)return rg()%5;
    int u=greedy26(z,j,style);
    if(u>=0)return u;
    return rand25()<(u==-2?.15f:style==2?.1f:.25f)?rg()%5:4;
}
