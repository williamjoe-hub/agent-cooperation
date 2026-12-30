#include "junctionscene30.h"
#include "mingle30.h"
extern "C" __declspec(dllexport) void lessons30(const int*g,int size,const int*states,int kind,float*features,int*menus){
    for(int j=0;j<size;j++){
        auto f=states+j*89;
        pier::Scene z{};
        z.init(f[0],f[1],f[2]);z.h[0]=f[3];z.h[1]=f[4];z.timer[0]=f[5];z.timer[1]=f[6];z.t=f[7];
        for(int c=0;c<81;c++)if(f[8+c])z.amount[z.stock[c]=f[8+c]]++;
        mingle::collect(g,z,kind,features+151*j,menus+22*j);
    }
}
