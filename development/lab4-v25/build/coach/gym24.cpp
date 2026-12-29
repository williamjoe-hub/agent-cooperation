// Independent training simulator. Only policies and small decision arrays ship.
// States, observations and actions are checked against the reference in gym24.py.
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <cassert>
#ifdef _WIN32
#define PUBLIC extern "C" __declspec(dllexport)
#else
#define PUBLIC extern "C"
#endif
using namespace std;
using B=uint8_t;
constexpr int MAXN=1024,MAXF=128;
struct World{
    int pose[2],hand[2],stage[2];
    B stock[MAXF];
};
static World all[MAXN];
static int n,width,length,board[MAXF],pot[MAXF],n_pots,offset[4],adj[4*MAXF][6],cols[MAXF][26],features;
static int spot[MAXF],design[2];
PUBLIC int prepare24(int N,int W,int L,const int* grid,const int* channel,int K){
    assert(N<=MAXN && L<=MAXF);
    n=N;width=W;length=L;n_pots=0;features=K;
    offset[0]=-width;offset[1]=width;offset[2]=1;offset[3]=-1;
    for(int c=0;c<L;c++){
        board[c]=grid[c];
        if(board[c]==8){
            assert(n_pots<2);pot[c]=n_pots;design[n_pots++]=c;
        }
        for(int j=0;j<26;j++)cols[c][j]=-1;
    }
    for(int j=0;j<K;j++){int code=channel[j];cols[code/26][code%26]=j;}
    for(int s=0;s<4*length;s++){
        if(board[s/4]!=1)continue;
        for(int a=0;a<6;a++){
            int t=s;
            if(a<4){int q=s/4+offset[a];t=4*(board[q]==1?q:s/4)+a;}
            adj[s][a]=t;
        }
    }
    return n_pots;
}
PUBLIC void reset24(const int *poses){
    memset(all,0,n*sizeof(World));
    for(int j=0;j<n;j++)for(int i=0;i<2;i++){
        int s=poses[2*j+i];all[j].pose[i]=s;
        all[j].hand[i]=1;all[j].stage[i]=23;
    }
}
PUBLIC void get24(int *buf){
    for(int i=0;i<n;i++){
        const auto&z=all[i];
        *buf++=z.pose[0];*buf++=z.pose[1];
        *buf++=z.hand[0];*buf++=z.hand[1];
        *buf++=z.stage[0];*buf++=z.stage[1];
        for(int t=0;t<length;t++)*buf++=z.stock[t];
    }
}
PUBLIC void observe24(int step, B* data){
    memset(data,0,2*n*features);
    for(int i=0;i<n;i++){
        const auto&z=all[i];
        B*v=data+2*i*features;
        auto put=[&](int c,int f,int val=1){
            int t=cols[c][f];if(t>=0)v[t]=B(val);
        };
        for(int j=0;j<2;j++){
            int s=z.pose[j],h=z.hand[j];int c=s/4;
            if(h==5)put(c,22);
            if(h==3)put(c,23);
            if(h==9){put(c,18,3);put(c,21);}
        }
        for(int j=0;j<n_pots;j++){
            int c=design[j],p=z.stage[j];
            if(p>=20)put(c,16,23-p);
            else{put(c,18,3);put(c,20,p);if(p==0)put(c,21);}
        }
        for(int c=0;c<length;c++)if(board[c]==2){
            int h=z.stock[c];
            if(!h)put(c,11);
            if(h==5)put(c,22);
            if(h==3)put(c,23);
            if(h==9){put(c,18,3);put(c,21);}
        }
        if(step>360)put(0,25);
        memcpy(v+features,v,features);
        for(int role=0;role<2;role++){
            for(int j=0;j<2;j++){
                int s=z.pose[role^j];int c=s/4;
                put(c,j);put(c,2+4*j+s%4);
            }
            v+=features;
        }
    }
}
constexpr int NF=14;
PUBLIC void move24(const B *actions, B *events){
    memset(events,0,2*n*NF);
    for(int j=0;j<n;j++){
        World &z=all[j];
        int a=actions[2*j],b=actions[2*j+1];
        int x=adj[z.pose[0]][a],y=adj[z.pose[1]][b];
        bool jam=x/4==y/4||(x/4==z.pose[1]/4&&y/4==z.pose[0]/4);
        if(jam){x=z.pose[0]/4*4+x%4;y=z.pose[1]/4*4+y%4;}
        for(int i=0;i<2;i++){
            int s=z.pose[i],&h=z.hand[i],v=i?b:a;
            int c=s/4+offset[s%4];
            B*r=events+(2*j+i)*NF;
            r[8]=jam&&adj[s][v]/4!=s/4;
            r[9]=(i?y:x)==s&&v!=5;
            if(v!=5)continue;
            if(board[c]==4&&h==1){h=3;r[0]=1;}
            else if(board[c]==6&&h==1){h=5;r[1]=1;}
            else if(board[c]==7&&h==9){h=1;r[5]=1;}
            else if(board[c]==8){
                int &p=z.stage[pot[c]];
                if(h==3&&p>20){p--;h=1;r[2]=1;r[3]=p==20;}
                else if(h==5&&p==0){p=23;h=9;r[4]=1;}
                else r[10]=1;
            }else if(board[c]==2){
                int v=z.stock[c];
                if(v&&h==1){h=v;z.stock[c]=0;r[6]=1;}
                else if(!v&&h!=1){z.stock[c]=B(h);r[7]=1;r[11]=h==3;r[12]=h==5;r[13]=h==9;h=1;}
                else r[10]=1;
            }else r[10]=1;
        }
        z.pose[0]=x;z.pose[1]=y;
        for(auto&t:z.stage)if(t&&t<=20)t--;
    }
}

