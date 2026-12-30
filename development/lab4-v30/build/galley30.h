// Short-horizon analytical cooking schedule. Uses distances and observations only.
// Costs are optimistically collision-free. The learned policy can override them.
namespace galley {
using namespace pier;
constexpr int DIM=1920;
CF float delay(int t){return min(96,max(0,t))*(1.f/64.f);}
CF float gap(int t){return min(24,max(-24,t))*(1.f/16.f);}
CF int cost(const int*g,int s,int c,int k){return dist(g,s,c)+after(g,s,c,k);}
struct Course {
    int feed[4],dish[4],move[4],plate,avoid;
    int tray,extra,penalty,penaltyB;
    // For each allocation, compute the elapsed time to feed all assigned onions,
    // then the earliest time at which that player could get a plate to the pot.
    CF void assign(const int*g,Scene&z,int p,int j,const int*dest,float*x) {
        int s=z.p[j],h=z.h[j],o=g[1],b=g[2],v=g[5],pot=g[3+p];
        int orig=s,depart=0;
        if(h==9){depart=dist(g,s,v);s=end(walk(g,s,v));}
        int firstMeal=cost(g,s,o,pot),nextDish=cost(g,s,b,pot);
        int firstJob=0;plate=1;
        int carry=dist(g,s,pot),rest=z.p[j^1]/4;
        int settle=end(walk(g,s,pot));
        int loop=cost(g,settle,o,pot),bowl=cost(g,settle,b,pot);
        // Each available item can be used once. Subsequent fetches must use
        // a different shelf. A shelf from the wrong side of a wall may be slower.
        int low=loop,high=loop,slot=0,other=0;
        int start=0,sh=0;
        for(int n=5;n<12;n++){
            int c=dest[n];if(c<0)continue;
            int item=z.stock[c];
            if(item==3){
                int a=cost(g,s,c,pot),d=cost(g,settle,c,pot);
                if(a<firstMeal)firstMeal=a,firstJob=n;
                if(d<low){high=low;other=slot;low=d;slot=n;}
                else if(d<high)high=d,other=n;
                sh++;
            }else if(item==5){
                int a=cost(g,s,c,pot);
                if(a<nextDish)nextDish=a,plate=n;
                else start++;
                bowl=min(bowl,cost(g,settle,c,pot));
            }
        }
        extra=0;
        if(h==3)firstMeal=carry,firstJob=p+2,nextDish+=24;
        if(h==5)nextDish=carry,plate=p+2,firstMeal+=18;
        if(h==9)plate=4;
        feed[0]=0;dish[0]=depart+nextDish;move[0]=plate;
        feed[1]=depart+firstMeal;
        int v1=slot&&slot==firstJob?high:low;
        int v2=slot&&slot!=firstJob&&other!=firstJob?high:loop;
        feed[2]=feed[1]+v1;
        feed[3]=feed[2]+v2;
        move[1]=move[2]=move[3]=(h==9?4:firstJob);
        int ordinary=feed[3],shelf=0;
        // Stage one or two onions on the way back to the dispenser. Cross-wall
        // pickups are priced from the pot side, independent of the drop side.
        if(h!=5) {
            int atO=h==3?s:end(walk(g,s,o));
            int firstO=h==3?0:dist(g,s,o);
            int via=0,target=0;
            int best=0,second=0,at=0;
            for(int n=5;n<9;n++){
                int c=dest[n];if(c<0||z.stock[c])continue;
                int no=cost(g,atO,c,o);
                int back=end(walk(g,end(walk(g,atO,c)),o));
                int a=depart+firstO+no+dist(g,back,pot)+cost(g,settle,c,pot);
                int b0=a+v1;
                int saving=feed[2]-a;
                if(saving>via){via=saving;target=n;}
                int d=cost(g,end(walk(g,s,o)),c,o)+cost(g,settle,c,pot)-loop;
                if(d<best)second=best,best=d,at=n;else if(d<second)second=d;
                if(h==3&&a<feed[2])shelf=n;
                if(h==3&&b0<ordinary)extra++;
            }
            if(via>0){
                feed[2]-=via;
                feed[3]=min(feed[3],feed[2]+min(loop,v1)+(at==target?second:best));
                if(h==3)move[2]=move[3]=target;
                else if(h==1)move[2]=move[3]=0;
            }
        }
        for(int l=1;l<=3;l++)dish[l]=feed[l]+bowl;
        int goal=h==9?v:h==5||h==3?pot:o;
        int plain=dist(g,orig,goal),obstacle=(walk(g,orig,goal,rest)&127);
        avoid=obstacle>=90?12:min(12,max(0,obstacle-plain));
        int work=z.count[j][2],serve=z.count[j][4],time=z.t;
        int recent=z.since[j][2];
        penalty=min(36,max(0,time-24-work*23)/5)+min(12,max(0,time-recent-35)/5);
        penaltyB=min(46,max(0,time-45-serve*61)/4);
        if(h==3)penalty/=3;
        if(h==5)penaltyB/=3;
        if(!j)penalty=penaltyB=0;
        tray=dist(g,settle,v);
        for(int l=0;l<=3;l++){
            float*r=x+l*4;
            r[0]=delay(feed[l]);r[1]=delay(dish[l]);r[2]=move[l]>=5;
            r[3]=gap((z.t+feed[l]+21+tray)-400);
        }
        x[16]=delay(loop);x[17]=delay(bowl);x[18]=delay(carry);
        x[19]=delay(tray);x[20]=gap(ordinary-feed[3]);x[21]=gap(avoid);
        x[22]=delay(penalty);x[23]=delay(penaltyB);
        x[24]=gap(low-loop);x[25]=gap(high-loop);x[26]=gap(v1-loop);
        x[27]=shelf>0;x[28]=sh*.25f;x[29]=start*.25f;x[30]=delay(depart);x[31]=extra*.25f;
    }
};
CF void describe(const int*g,Scene&z,float*x,const int*dest) {
    x+=1408;
    for(int j=0;j<512;j++)x[j]=0;
    for(int p=0;p<2;p++){
        float *f=x+256*p;
        Course a,b;a.assign(g,z,p,0,dest,f);b.assign(g,z,p,1,dest,f+32);
        int v=z.timer[p],need=z.want(p);
        int best[6]={999,999,999,999,999,999};
        int row[6]={};
        for(int i=0;i<=need;i++)for(int c=0;c<2;c++){
            int j=need-i,food=max(a.feed[i],b.feed[j]),ready=need?food+20:v+1;
            int plate=c?b.dish[j]:a.dish[i];
            int tray=c?b.tray:a.tray;
            int done=max(ready,plate)+tray;
            int reserve=(need?max(a.feed[i],b.feed[j]+(j?b.penalty:0))+20:v+1);
            int adjusted=max(reserve,plate+(c?b.penaltyB:0))+tray;
            int id=2*i+c;
            float*r=f+64+12*id;
            r[0]=1.f;r[1]=delay(done);r[2]=delay(adjusted);r[3]=gap(ready-plate);
            r[4]=gap(a.feed[i]-b.feed[j]);r[5]=gap(400-z.t-done);
            r[6]=gap(400-z.t-adjusted);r[7]=gap(adjusted-done);
            r[8]=done+z.t<=400;r[9]=adjusted+z.t<=400;
            r[10]=delay(plate);r[11]=delay(ready);
            int costs[6]={done,adjusted,j?999:done,c?999:done,(j||c)?999:done,
                          max(need?max(a.feed[i]+(i?a.avoid:0),b.feed[j]+(j?b.avoid:0))+20:v+1,plate+(c?b.avoid:a.avoid))+tray};
            for(int k=0;k<6;k++)if(costs[k]<best[k])best[k]=costs[k],row[k]=id;
        }
        for(int k=0;k<6;k++){
            int id=row[k],i=id/2,j=need-i,c=id&1;
            float*r=f+160+16*k;
            r[0]=delay(best[k]);r[1]=gap(best[k]-best[0]);r[2]=gap(400-z.t-best[k]);
            r[3]=i*.33f;r[4]=j*.33f;r[5]=c;
            r[6]=i==0;r[7]=j==0;r[8]=c&&!i;r[9]=!c&&!j;
            int u=c&&!i?-1:a.move[i],w=(!c&&!j)?-1:b.move[j];
            r[10]=u==0;r[11]=u==1;r[12]=u==p+2;r[13]=u>=5;
            r[14]=w==0;r[15]=w==1;
        }
    }
}
}
