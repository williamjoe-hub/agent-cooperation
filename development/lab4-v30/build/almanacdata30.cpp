#include "junctionscene30.h"
#include "almanac30.h"
#include <cstdint>
using namespace pier;
extern "C" __declspec(dllexport) int teacher30(const int*g,int n,const int*seats,const uint8_t*tr,
                 float*batch,int16_t*label,int*orders){
    for(int i=0;i<n;i++){
        Scene z{};z.init(seats[3*i],seats[3*i+1],seats[3*i+2]);int total=0;
        for(int t=0;t<400;t++){
            int f=i*400+t;
            int a=tr[4*f],b=tr[4*f+1];if(a>5||b>5)return -f-1;
            almanac::fields(g,z,batch+f*256);
            int c=cell(g,z.p[1]),ty=type(g,c),v=z.h[1];
            int fed,cooked,sold,bump;z.tick(g,a,b,fed,cooked,sold,bump);total+=sold;
            int act=-1;
            if(v!=z.h[1]){
                if(ty<=2)act=ty-1;
                else if(ty<=4)act=ty-3+(v==3?2:4);
                else if(ty==5)act=6;
                else if(v==1)act=z.h[1]==3?7:z.h[1]==5?8:9;
                else act=v==3?10:11;
            }
            auto row=label+8*f;
            row[0]=b;row[1]=act;row[4]=sold;
            row[5]=z.p[1]/4;row[6]=z.h[1];row[7]=fed+cooked;
        }
        orders[i]=total;
        int event=12,second=12,wait=100,lag=100,stage=100;
        for(int t=399;t>=0;t--){
            auto row=label+8*(i*400+t);
            if(row[1]>=0){second=event;event=row[1];wait=0;}else wait++;
            lag=row[4]?0:lag+1;stage=row[7]?0:stage+1;
            int firstgoal=wait<=27?event:12;int later=wait<=23?second:12;
            row[1]=firstgoal;row[2]=later;row[3]=min(7,wait/2);row[4]=min(7,lag/6);
            row[5]=t<398?row[16]:4;row[6]=t<394?row[48]:4;row[7]=min(3,stage/4);
        }
    }
    return 0;
}
extern "C" __declspec(dllexport) void smooth30(float*obs,int n,int backwards){
    for(int i=0;i<n;i++){
        float a[64]={};
        for(int j=0;j<400;j++){
            float *v=obs+(i*400+(backwards?399-j:j))*64;
            for(int h=0;h<32;h++)v[h]=a[h]=a[h]*.81f+v[h]*.19f;
            for(int h=32;h<64;h++)v[h]=a[h]=a[h]*.96875f+v[h]*.03125f;
        }
    }
}

