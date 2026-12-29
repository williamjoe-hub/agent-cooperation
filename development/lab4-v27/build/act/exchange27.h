// Learn which side can finish a transfer by its deadline. Track pickup and deposit
// events for each item at each visible crossing in this single kitchen.
struct Exchange:Basic{
    int arrival[NS][2]={},changed[NS]={},accepted[NS][2]={},rejected[NS][2]={};
    int holder[NS]={},sincehand[2]={},moved[2]={},served[2][2]={};
    int order[2]={},lastcook[2]={},drying=0,departed[NS]={},first[2]={};
    float motion[2][NS]={},speed[2]={};
    void note(const World&x,const World&z,int i,int a,int t){
        Basic::note(x,z,i,a,t);
        drying++;
        for(int u=0;u<2;u++){
            int j=i^u,s=x.pose[j],q=z.pose[j],v=x.hand[j],h=z.hand[j],c=s/4+offset[s%4];
            auto old=paths(s),now=paths(q);
            sincehand[u]++;
            moved[u]+=s/4!=q/4;
            speed[u]=speed[u]*.92f+.08f*(s/4!=q/4);
            for(int k=0;k<NS;k++){
                int gate=shelf[k];
                motion[u][k]=(h!=v?0.f:.72f*motion[u][k]+clamp(int(old[gate].d)-now[gate].d,-1,1));
                if(h!=v&&gate==c){
                    if(h==1){
                        holder[k]=1+u;changed[k]=t;
                        arrival[k][v==5]++;
                    }else{
                        departed[k]=t;
                        if(holder[k]==1+u)rejected[k][h==5]++;
                        else if(holder[k])accepted[k][h==5]++;
                        holder[k]=0;
                    }
                }
            }
            if(h!=v){
                if(v==9&&board[c]==7)order[u]++;
                if(board[c]==8){
                    drying=0;served[::pot[c]][h==9]++;
                    lastcook[::pot[c]]=t;
                }
                if(v==1&&h==3&&board[c]==4)first[u]=t;
                sincehand[u]=0;
            }
        }
    }
    int features(const World&z,int i,int t,float*f,float*h){
        int n=Basic::features(z,i,t,f,h);
        assert(n<=CORE_IN);
        fill(f+n,f+NIN,0.f);n=CORE_IN;
        int feed=side?i:i^1,cook=feed^1,left=400-t;
        auto b=paths(z.pose[feed]),r=paths(z.pose[cook]);
        int count=0,bowls=0,need=0,hot=23;
        int firstReady=230,lastReady=230;
        auto add=[&](float val){f[n++]=val;};
        for(int k=0;k<NS;k++){
            int p=shelf[k],item=z.stock[p],u=b[p].d,v=r[p].d;
            count+=item==3;bowls+=item==5;
            int dt=t-changed[k];
            add(item&&dt>=13);add(item&&dt>=23);add(item&&!accepted[k][item==5]&&dt>18);
            add(departed[k]&&t-departed[k]<20);
            for(int w=0;w<2;w++){
                int yes=accepted[k][w],no=rejected[k][w];
                add(yes>0);add(no>0);add(min(4,yes)*.25f);add(float(yes-no)/(1+yes+no));
                add(min(6,arrival[k][w])*.15f);
                add(motion[w][k]*.25f);add(motion[w][k]>1.25f);
            }
            add(clamp(u-v,-9,9)*.105f);add(u<=v);add(u+2<=v);add(v+2<=u);
            int timing= item ? v : max(u+1,v);
            for(int j=0;j<2;j++){
                int c=design[j],w=z.stage[j];
                auto edge=paths(r[p].end)[c];
                int d=timing+edge.d;
                int to=near_goal(edge.end);
                add(edge.d*.11f);add(clamp(w+1-d,-14,14)*.07f);
                add(w<=20&&d<=w+1);add(w<=20&&left>=max(d,w+1)+to);
                add(w==21&&left>=d+21+to);
                if(item==5&&w<=20)firstReady=min(firstReady,max(d,w+1)+to);
                if(item==3&&w==21)lastReady=min(lastReady,d+21+to);
            }
        }
        assert(n==CORE_IN+32*NS);
        for(int j=0;j<2;j++){
            int w=z.stage[j],c=design[j];
            need+=max(0,w-20);hot=min(hot,w);
            add(lastcook[j]>0&&t-lastcook[j]<20);add(1.f*served[j][0]/(1+served[0][0]+served[1][0]));
            add(served[j][1]!=0);add(served[j][0]==0&&t>=45);
            int eta=r[c].d,deliver=near_goal(r[c].end);
            add(eta*.08f);add(deliver*.11f);
            add(max(eta,w+1)+deliver<=left&&w<=20);add(w==21&&eta+21+deliver<=left);
            add(z.hand[cook]==3&&w==21);add(z.hand[cook]==5&&w<=20);
        }
        for(int u=0;u<2;u++){
            add(speed[u]);add(min(1.f,sincehand[u]*.04f));add(sincehand[u]>=9);add(sincehand[u]>=22);
            add(order[u]>0);add(order[u]*35.f/(t+30));add(first[u]>0);add(1.f*moved[u]/(t+3));
        }
        for(int h:{5,10,15,20,25,30,35,40,46,56})add(left<=h);
        add(bowls==0);add(bowls>1);add(need>count);add(need<count);add(need==0);
        add(hot<=20&&!bowls);add(count==0);add(count>=3);add(drying>23);add(drying>43);
        add(firstReady<=left);add(lastReady<=left);add(left<firstReady&&left<lastReady);
        add(z.hand[feed]==5&&z.hand[cook]==5);add(z.hand[feed]==3&&z.hand[cook]==3);
        return n;
    }
    static int near_goal(int s){
        int best=100;for(int n=0;n<npass;n++)best=min(best,int(paths(s)[pass[n]].d));return best;
    }
};
EXEC25(NIN,80,48,NA,16,Exchange)
using forkmemory=Exchange;
#include "resume25.h"
